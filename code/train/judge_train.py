# -*- coding: utf-8 -*-
"""S2G-Judge（検索の途中で「いまの資料で確かめられない事実」を挙げるモデル）の学習データ作りと、学習後の確かめ。
Colab 上でだけ実行する（手元では実行しない。ルール 6.2）。

    python -B judge_train.py build   --data <judgeq_v1__runXXX.jsonl> --gold <judgeq_v1 の gold.json> --local-data <dir> --out <dir>
    python -B judge_train.py evaldev --dir <dir> --model base|merged

学習（LoRA）と、統合・アップロードは、回答モデルと同じコード（reader_train.py の train・remerge.py）を使う。
build が書き出す train.jsonl は、reader_train.py の train が読む形（prompt と target）にしてある。

ラベルの作り方（すべて文字列の照合による機械的な処理。人が内容を見て決めることも、ほかの LLM に決めさせることもしない）
    JEMHopQA の各問題には、答えを導く事実が [主語, 関係, [目的語, ...]] の形で、調べる順に付いている。
    状態（Judge に見せる資料の組）ごとに、
      1) 事実が「資料で確かめられる」= 見せる本文（タイトル + 本文の先頭 JUDGE_CHARS 文字）に、主語と目的語の両方が書かれている
         チャンクがある（主語は、かっこ書きを除いた呼び名でもよい。目的語が主語の一部のときは、主語を除いた本文で目的語を探す）
      2) 確かめられない最初の事実があれば、sufficient = false、target = その事実の主語、slot = その事実の関係
      3) すべて確かめられるなら、sufficient = true、target・slot = 答えの根拠になる事実（final_hops の最後）の主語と関係
    target の名前が質問文にも見せる本文にも無い状態は、学習に使わない（モデルが書き写せない名前を覚えさせないため）。

状態の作り方
    real  : data ノートブックが書き出した、本番と同じ検索の資料（上位 JUDGE_CONTEXT_K 件。並びもそのまま）
    none  : 検索で取れたチャンクのうち、どの事実も確かめられないものだけ（real で何かが確かめられる問題だけ）
    only<i>: i 番目の事実だけが確かめられるチャンク 1 件 + どの事実も確かめられないチャンク（チャンクを替えて ONLY_VARIANTS 通り。
            2 通り目の名前は only<i>b）
    all   : すべての事実が確かめられるチャンクの組 + どの事実も確かめられないチャンク
    real 以外は並びを入れ替える。事実が確かめられるチャンクは、検索で取れたものを先に使い、無ければ問題集の根拠チャンク
    （配布チャンク）から取る。ラベルは、できあがった状態に上の 1)〜3) を当てはめて決める（作り方の名前からは決めない）。

記録とログには、件数・割合・長さなどの集計値だけを書く（質問・資料・ラベルの中身は書かない）。
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import unicodedata

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_common as lc  # noqa: E402

PROMPT_FILE = "judge_prompt.py"      # 指示文（_tools/cells/ の同名のファイル。run ノートブックの S2G のセルにも同じものが入る）
DEV_TENTHS = 1                       # 学習に使わずに確かめる問題の割合（q_id のハッシュ値を 10 で割った余りがこれ未満。10 分の 1）
MAX_GOLD_FETCH = 10                  # 事実 1 つにつき、配布チャンクから取り出す根拠チャンクの上限（検索で取れなかったもの。
                                     # 見せる本文〔先頭 JUDGE_CHARS 文字〕で確かめられるものだけが、状態づくりに使われる）
ONLY_VARIANTS = 2                    # 「事実 1 つだけが確かめられる」状態を、根拠・まぎらわしいチャンクを替えて何通り作るか
MIN_KIND_EXAMPLES = 20               # ラベルの種類（named・bridge・sufficient）ごとの例がこれより少なければ、学習に進まずに止める
MIN_REAL_SEEN_RATE = 0.05            # 検索で取れた資料（real）で、事実が 1 つ以上確かめられる問題の割合がこれより低ければ止める
MAX_TOKENS = 3000                    # 入力 + 出力のトークン数がこれを超える例は使わない（reader_train.py の train の上限は 3072）
# 出力の形。run ノートブックの S2G のセル（_tools/cells/s2g_lite.py の _S2G_SCHEMA）と同じ
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "target": {"type": "string"},
        "slot": {"type": "string"},
    },
    "required": ["sufficient", "target", "slot"],
}
# 確かめるときの生成設定。run ノートブックの S2G のセル（_s2g_generate）と同じ値にする
EVAL_SAMPLING = {"max_tokens": 96, "temperature": 0.0, "top_p": 1.0, "top_k": 20}
EVAL_MAX_MODEL_LEN = 4096            # 同上（S2G_MAX_MODEL_LEN）
_PAREN_NAME = re.compile(r"^(.+?)\s*[\(（](.+)[\)）]$")


def _hash(text):
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def load_prompt(cells_dir):
    """指示文のファイルを読み込む。戻り値は (名前空間, ファイルの中身の SHA-1)。SHA-1 は、run ノートブックを作るときに
    「学習のときと同じ指示文か」を照合するのに使う（改行コードの違いは無視する）"""
    with open(os.path.join(cells_dir, PROMPT_FILE), encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n")
    namespace = {}
    exec(compile(text, PROMPT_FILE, "exec"), namespace)      # 定数と関数の定義だけのファイル
    return namespace, hashlib.sha1(text.encode("utf-8")).hexdigest()


def target_text(sufficient, target, slot):
    """学習で覚えさせる出力（JSON 1 つ。項目の順は JUDGE_SCHEMA と同じ）"""
    return json.dumps({"sufficient": bool(sufficient), "target": target, "slot": slot}, ensure_ascii=False)


# ---------------------------------------------------------------------
# build: 状態とラベルを作る
# ---------------------------------------------------------------------
def subject_names(subject):
    """主語の呼び名: 主語そのものと、「佐藤健 (俳優)」のようなかっこ書きを除いたもの（あれば）"""
    names = [subject]
    m = _PAREN_NAME.match(subject)
    if m and m.group(1).strip():
        names.append(m.group(1).strip())
    return names


def prepare_hops(item, eb):
    """事実（主語・関係・目的語）を照合用に整える。照合できない事実（主語・目的語が短すぎる、関係が空）がある問題は None"""
    hops = []
    for h in item.get("hops") or []:
        subject, relation = str(h.get("subject") or "").strip(), str(h.get("relation") or "").strip()
        objects = [o for o in (eb.norm(x) for x in (h.get("objects") or [])) if len(o) >= eb.MIN_OBJECT_LEN]
        subjects = [s for s in dict.fromkeys(eb.norm(n) for n in subject_names(subject)) if len(s) >= eb.MIN_OBJECT_LEN]
        if len(eb.norm(subject)) < eb.MIN_OBJECT_LEN or not relation or not objects:
            return None
        hops.append({"subject": subject, "relation": relation, "subjects_n": subjects, "objects_n": objects,
                     "chunks": [int(c) for c in (h.get("chunks") or [])]})
    return hops or None


def shown_text(chunk, chars, eb):
    """Judge に見せる本文（タイトル + 本文の先頭 chars 文字）を、照合用に正規化したもの"""
    return eb.norm(chunk["title"] + "\n" + chunk["text"][:chars])


def hop_mask(hops, text_n, eb):
    """見せる本文 1 件で、どの事実が確かめられるか（主語〔かっこ書きを除いた呼び名でも可〕と目的語の両方が書かれているか）。
    目的語が主語の一部のとき（主語「東京都立大学」・目的語「東京都」など）は、主語を取り除いた本文で目的語を探す
    （主語が書かれているだけで、確かめられたことにしないため）"""
    out = []
    for h in hops:
        if not any(eb._contains(text_n, s) for s in h["subjects_n"]):
            out.append(False)
            continue
        found = False
        for o in h["objects_n"]:
            if any(o in s for s in h["subjects_n"]):
                stripped = text_n
                for s in sorted(h["subjects_n"], key=len, reverse=True):
                    stripped = stripped.replace(s, "|")
                found = eb._contains(stripped, o)
            else:
                found = eb._contains(text_n, o)
            if found:
                break
        out.append(found)
    return tuple(out)


def reachable_name(subject, question_n, texts_n, eb):
    """調べる対象の名前として書かせる文字列。主語そのもの（無ければ、かっこ書きを除いたもの）が、質問文か見せる本文に
    書かれていればそれを返す。どちらにも無ければ None（モデルが書き写せない名前は覚えさせない）"""
    for name in subject_names(subject):
        n = eb.norm(name)
        if len(n) >= eb.MIN_OBJECT_LEN and (eb._contains(question_n, n) or any(eb._contains(t, n) for t in texts_n)):
            return name
    return None


def label_state(question_n, hops, final_hops, texts_n, eb):
    """状態 1 つのラベルを決める（モジュール冒頭の 1)〜3)）。戻り値は (ラベル, 事実ごとの「確かめられるか」)。
    target の名前が質問文にも見せる本文にも無いときは (None, …)"""
    masks = [hop_mask(hops, t, eb) for t in texts_n]
    seen = [any(m[i] for m in masks) for i in range(len(hops))]
    missing = [i for i, ok in enumerate(seen) if not ok]
    if missing:
        index, sufficient = missing[0], False
    else:
        finals = [i for i in (final_hops or []) if isinstance(i, int) and 0 <= i < len(hops)]
        index, sufficient = (finals[-1] if finals else len(hops) - 1), True
    target = reachable_name(hops[index]["subject"], question_n, texts_n, eb)
    if target is None:
        return None, seen
    if sufficient:
        kind = "sufficient"
    else:
        kind = "named" if eb.norm(target) in question_n else "bridge"     # bridge: 質問文に無い名前（資料から書き写す）
    return {"sufficient": sufficient, "target": target, "slot": hops[index]["relation"], "hop": index, "kind": kind}, seen


def _unique_chunks(chunks):
    out, seen = [], set()
    for c in chunks:
        cid = int(c["chunk_id"])
        if cid not in seen:
            seen.add(cid)
            out.append({"chunk_id": cid, "title": c["title"], "text": c["text"]})
    return out


def build_states(row, hops, store, k, chars, eb, rng):
    """1 問ぶんの状態を作る。戻り値は ([(状態の種類, チャンクのリスト), ...], 配布チャンクから取り出した根拠チャンクの数)"""
    real = _unique_chunks(row.get("contexts") or [])[:k]
    pool = _unique_chunks((row.get("contexts") or []) + (row.get("h1") or []) + (row.get("h2") or []))
    pool_ids = {c["chunk_id"] for c in pool}
    extra_ids = []
    for h in hops:
        extra_ids += [cid for cid in h["chunks"] if cid not in pool_ids][:MAX_GOLD_FETCH]
    extra_ids = list(dict.fromkeys(extra_ids))
    extra = _unique_chunks(store.get(extra_ids)) if extra_ids else []
    every = pool + extra                                   # 検索で取れたものを先に、配布チャンクから取った根拠をあとに
    mask = {c["chunk_id"]: hop_mask(hops, shown_text(c, chars, eb), eb) for c in every}
    clean = [c for c in pool if not any(mask[c["chunk_id"]])]     # 検索で取れたが、どの事実も確かめられないチャンク

    def fill(evidence, offset=0):
        """根拠のチャンクに clean（offset 件目から）を足して k 件にし、並びを入れ替える。k 件にならなければ None"""
        used = {c["chunk_id"] for c in evidence}
        need = k - len(evidence)
        if need < 0:
            return None
        candidates = [c for c in clean if c["chunk_id"] not in used]
        rest = candidates[offset:offset + need]
        if len(rest) < need:                       # offset から先が足りなければ、うしろの need 件を使う
            rest = candidates[-need:] if need else []
        if len(rest) < need:
            return None
        chunks = list(evidence) + rest
        rng.shuffle(chunks)
        return chunks

    states = [("real", real)] if len(real) == k else []
    if any(any(mask[c["chunk_id"]]) for c in real):
        none = fill([])
        if none:
            states.append(("none", none))
    for i in range(len(hops)):
        only = [c for c in every if mask[c["chunk_id"]][i] and sum(mask[c["chunk_id"]]) == 1]
        for v in range(ONLY_VARIANTS if only else 0):
            # 2 通り目は、根拠のチャンク（あれば別のもの）と、まぎらわしいチャンクを替える（同じ組になったら、あとで除かれる）
            chunks = fill([only[v % len(only)]], offset=v * (k - 1))
            if chunks:
                states.append(("only%d%s" % (i, "" if v == 0 else "bcdefgh"[min(v, 7) - 1]), chunks))
    chosen, covered = [], [False] * len(hops)
    for i in range(len(hops)):
        if covered[i]:
            continue
        chosen_ids = {c["chunk_id"] for c in chosen}
        candidates = [c for c in every if mask[c["chunk_id"]][i] and c["chunk_id"] not in chosen_ids]
        if not candidates:
            break
        chosen.append(candidates[0])
        covered = [covered[j] or mask[candidates[0]["chunk_id"]][j] for j in range(len(hops))]
    if all(covered):
        chunks = fill(chosen)
        if chunks:
            states.append(("all", chunks))
    out, seen = [], set()
    for kind, chunks in states:               # 同じチャンクの組は 1 つだけ（real を優先）
        key = frozenset(c["chunk_id"] for c in chunks)
        if key not in seen:
            seen.add(key)
            out.append((kind, chunks))
    return out, len(extra)


def _percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * fraction))] if values else None


def cmd_build(args):
    from transformers import AutoTokenizer
    import evalset_builder as eb          # 正規化と照合は、評価セットの根拠チャンクを決めたときと同じ関数を使う（同じフォルダに写してある）
    import lora00_feasibility as feas     # 学習のときと同じ方法でトークン数を数える

    namespace, prompt_sha1 = load_prompt(args.cells_dir)
    prompt_fn, k, chars = namespace["judge_prompt"], int(namespace["JUDGE_CONTEXT_K"]), int(namespace["JUDGE_CHARS"])
    gold = {}
    for path in args.gold:            # 学習用の問題集の正解（評価セットではない）。事実の並びを使う
        with open(path, encoding="utf-8") as f:
            for it in json.load(f)["items"]:
                gold.setdefault(it["q_id"], it)
    rows = {}
    for path in args.data:            # data ノートブックが書き出した、検索で取れた資料
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    rows.setdefault(row["q_id"], row)
    store = lc.ChunkStore(args.local_data)
    tokenizer = AutoTokenizer.from_pretrained(lc.BASE_MODEL, revision=lc.BASE_REVISION)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    count = collections.Counter()
    by_state, by_kind, by_type_kind, by_state_kind, real_seen = (collections.Counter() for _ in range(5))
    questions = {"train": set(), "dev": set()}
    out = {"train": [], "dev": []}
    tokens, chars_per_prompt, ratio_max = [], [], 0.0
    for n_done, q_id in enumerate(sorted(rows)):
        if n_done % 100 == 0:          # 進み具合（ノートブックが「出力が止まった」とみなさないように、ときどき出力する）
            print("[judge] 学習データ作り %d / %d 問" % (n_done, len(rows)), flush=True)
        row, item = rows[q_id], gold.get(q_id)
        if item is None:
            count["skip_no_gold"] += 1
            continue
        hops = prepare_hops(item, eb)
        if hops is None:
            count["skip_unmatchable_fact"] += 1
            continue
        split = "dev" if _hash(q_id) % 10 < DEV_TENTHS else "train"
        rng = random.Random("%s|%s" % (args.seed, q_id))
        question_n = eb.norm(row["question"])
        states, n_fetched = build_states(row, hops, store, k, chars, eb, rng)
        count["gold_chunks_fetched"] += n_fetched
        if not states:
            count["skip_no_state"] += 1
            continue
        used = 0
        for state, chunks in states:
            texts_n = [shown_text(c, chars, eb) for c in chunks]
            label, seen = label_state(question_n, hops, item.get("final_hops"), texts_n, eb)
            if state == "real":
                real_seen["%d/%d" % (sum(seen), len(hops))] += 1
            if label is None:
                count["drop_target_unreachable"] += 1
                continue
            example = {"q_id": q_id, "state": state, "prompt": prompt_fn(row["question"], chunks),
                       "target": target_text(label["sufficient"], label["target"], label["slot"]),
                       "label": {"sufficient": label["sufficient"], "target": label["target"], "slot": label["slot"]},
                       "kind": label["kind"], "type": str(item.get("type") or "?"),
                       "chunk_ids": [c["chunk_id"] for c in chunks]}
            encoded = feas.encode(tokenizer, example, 10 ** 9, end_id)
            n_tokens = len(encoded[0]) + len(encoded[1])
            if n_tokens > MAX_TOKENS:
                count["drop_too_long"] += 1
                continue
            tokens.append(n_tokens)
            chars_per_prompt.append(len(example["prompt"]))
            ratio_max = max(ratio_max, n_tokens / max(1, len(example["prompt"])))
            out[split].append(example)
            used += 1
            by_state[state] += 1
            by_kind[label["kind"]] += 1
            by_type_kind["%s/%s" % (example["type"], label["kind"])] += 1
            by_state_kind["%s/%s" % (state, label["kind"])] += 1
        if used:
            questions[split].add(q_id)
    if not out["train"] or not out["dev"]:
        raise RuntimeError("学習の例か、確かめ用の例が 1 つも無い（学習 %d・確かめ %d）" % (len(out["train"]), len(out["dev"])))
    os.makedirs(args.out, exist_ok=True)
    for split, items in out.items():
        with open(os.path.join(args.out, split + ".jsonl"), "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats = {"questions_in_data": len(rows), "questions_in_gold": len(gold),
             "questions": {s: len(q) for s, q in questions.items()}, "train": len(out["train"]), "dev": len(out["dev"]),
             "counts": dict(count), "by_state": dict(by_state), "by_kind": dict(by_kind),
             "by_type_kind": dict(by_type_kind), "by_state_kind": dict(by_state_kind),
             "real_state_facts_seen": dict(real_seen),
             "dev_by_kind": dict(collections.Counter(it["kind"] for it in out["dev"])),
             "prompt_chars": {"mean": round(sum(chars_per_prompt) / len(chars_per_prompt)), "max": max(chars_per_prompt)},
             "tokens": {"median": _percentile(tokens, 0.5), "p95": _percentile(tokens, 0.95), "max": max(tokens)},
             "tokens_per_char_max": round(ratio_max, 3),
             "prompt": "judge_prompt", "prompt_sha1": prompt_sha1, "k": k, "chars": chars, "seed": args.seed,
             "dev_tenths": DEV_TENTHS, "max_tokens": MAX_TOKENS, "data": [os.path.basename(p) for p in args.data]}
    # 歯止め: ラベル作りが系統的に外れていたら（ある種類の例がほとんど無い、検索の資料で事実が 1 つも確かめられない、など）、
    # 数時間の学習に進む前に止める。集計（build.json）は先に書いておく（何が足りなかったかを記録で見られるように）
    n_real = sum(real_seen.values())
    n_real_any = sum(v for key, v in real_seen.items() if not key.startswith("0/"))
    problems = ["%s の例が %d（%d 以上が必要）" % (kind, by_kind.get(kind, 0), MIN_KIND_EXAMPLES)
                for kind in ("named", "bridge", "sufficient") if by_kind.get(kind, 0) < MIN_KIND_EXAMPLES]
    if n_real == 0 or n_real_any / n_real < MIN_REAL_SEEN_RATE:
        problems.append("検索で取れた資料で、事実が 1 つ以上確かめられる問題が %d / %d（%.0f%% 以上が必要）"
                        % (n_real_any, n_real, MIN_REAL_SEEN_RATE * 100))
    stats["guard_problems"] = problems
    lc.write_json(os.path.join(args.out, "build.json"), stats)
    print("[judge] 学習の例 %d（%d 問）・確かめ用の例 %d（%d 問）。ラベルの種類ごとの数: %s"
          % (len(out["train"]), len(questions["train"]), len(out["dev"]), len(questions["dev"]), dict(by_kind)), flush=True)
    if problems:
        raise RuntimeError("学習データが想定と違うので、学習に進まない: " + " / ".join(problems))


# ---------------------------------------------------------------------
# evaldev: 学習に使わなかった問題の状態で、ラベルとどれだけ合うかを数える
# ---------------------------------------------------------------------
def _flat(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)).lower())


def cmd_evaldev(args):
    """学習に使わなかった問題（dev）の状態に、run ノートブックの S2G のセルと同じ使い方の vLLM で答えさせる（集計だけを記録）。
    1 回のプロセスで起動する vLLM は 1 つだけ（--model で、元のモデルか統合したモデルかを選ぶ）"""
    import contextlib
    import importlib
    log = lc.ProgressLog(args.log)
    try:
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    with open(os.path.join(args.dir, "dev.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.model == "base":
        model_path, kwargs = lc.BASE_MODEL, {"revision": lc.BASE_REVISION}
    else:
        model_path, kwargs = os.path.join(args.dir, "merged"), {}
    llm = LLM(model=model_path, dtype="float16", max_model_len=EVAL_MAX_MODEL_LEN, gpu_memory_utilization=0.5,
              enforce_eager=True, seed=42, limit_mm_per_prompt={"image": 0, "video": 0}, **kwargs)
    params = SamplingParams(seed=42, **EVAL_SAMPLING, structured_outputs=StructuredOutputsParams(json=JUDGE_SCHEMA))
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], params, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False})
    names = ("n", "parsed", "sufficient", "target", "target_loose", "slot", "target_slot", "all")
    counts = collections.defaultdict(lambda: dict.fromkeys(names, 0))
    said_sufficient = 0
    for o, r in zip(outs, rows):
        try:
            d = json.loads(o.outputs[0].text)
        except Exception:
            d = None
        ok = (isinstance(d, dict) and isinstance(d.get("sufficient"), bool) and isinstance(d.get("target"), str)
              and isinstance(d.get("slot"), str))
        gold = r["label"]
        hit = dict.fromkeys(names, False)
        hit["n"] = True
        if ok:
            target, gold_target = _flat(d["target"]), _flat(gold["target"])
            hit["parsed"] = True
            hit["sufficient"] = d["sufficient"] == gold["sufficient"]
            hit["target"] = target == gold_target
            hit["target_loose"] = hit["target"] or (len(target) >= 2 and (target in gold_target or gold_target in target))
            hit["slot"] = _flat(d["slot"]) == _flat(gold["slot"])
            hit["target_slot"] = hit["target"] and hit["slot"]
            hit["all"] = hit["target_slot"] and hit["sufficient"]
            said_sufficient += d["sufficient"]
        for group in ("all_kinds", "kind:" + str(r.get("kind")), "state:" + str(r.get("state"))):
            for name in names:
                counts[group][name] += hit[name]
    result = {"model": args.model, "n": len(rows), "said_sufficient": said_sufficient, "sampling": EVAL_SAMPLING, "groups": {}}
    for group, c in sorted(counts.items()):
        n = max(1, c["n"])
        result["groups"][group] = dict({"n": c["n"]}, **{name: round(c[name] / n, 3) for name in names if name != "n"})
    lc.write_json(os.path.join(args.dir, "evaldev_%s.json" % args.model), result)
    log.note("judge_evaldev", ok=True, model=args.model, n=len(rows), said_sufficient=said_sufficient,
             **{k: v for k, v in result["groups"].get("all_kinds", {}).items() if k != "n"})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--data", nargs="+", required=True)   # data ノートブックが書き出した、検索で取れた資料（複数可）
    p.add_argument("--gold", nargs="+", required=True)   # 学習用の問題集の gold.json（事実の並び。複数可）
    p.add_argument("--local-data", default="/content/rag_data")   # 配布チャンクの置き場所（ノートブックが先に取得しておく）
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cells-dir", default=os.path.join(os.path.dirname(HERE), "_tools", "cells"))
    p = sub.add_parser("evaldev")
    p.add_argument("--dir", required=True)
    p.add_argument("--model", choices=["base", "merged"], required=True)
    p.add_argument("--log", default="")
    args = parser.parse_args()
    {"build": cmd_build, "evaldev": cmd_evaldev}[args.cmd](args)


if __name__ == "__main__":
    main()
