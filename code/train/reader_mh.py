# -*- coding: utf-8 -*-
"""回答モデル reader_v4 の学習データ作り（複数記事の問題を厚くする）と、学習後の確かめ。Colab 上でだけ実行する
（手元では実行しない。ルール 6.2）。

    python -B reader_mh.py build   --mh-data <judgeq_v1__run047.jsonl> --mh-gold <judgeq_v1 の gold.json>
                                   --sa-data <trainq_v2_s1__run009.jsonl> ... --local-data <dir> --prompt p3y --out <dir>
    python -B reader_mh.py evaldev --dir <dir> --label merged
    python -B reader_mh.py evaldev --dir <dir> --label ref --model-path <user/reader_v3> --revision <コミット>

学習（LoRA）と、統合・アップロードは、これまでの回答モデルと同じコード（reader_train.py の train・remerge.py）を使う。
build が書き出す train.jsonl は、reader_train.py の train が読む形（prompt と target）。

ねらい
    本番の問題は、複数の記事をまたぐ問題。reader_v3 までの学習データは、1 記事で答えられる問題（正解のチャンクが資料の 1 番目に
    来やすい）がほとんどで、複数記事の問題は 6,800 例のうち 98 例だった。本番では、同じ 5 件の資料でも、答えのあるチャンクを
    前に置くほど点が上がった（4 番目 → 2 番目 → 1 番目で 157.5 → 172.5 → 176.5 点）。回答モデルが、先頭に無いチャンクを
    根拠に選べていない。このデータ作りでは、
      1) 複数記事の問題（JEMHopQA の train のうち評価セットに入れなかったもの）を、いまの本番と同じ検索・同じ並びの資料で使う
      2) 同じ問題を、答えのチャンクの位置だけを変えて何通りか入れる（どの位置にあっても根拠に選べるように）
      3) 答えのチャンクが検索で取れなかった問題は、正解のチャンク（根拠がはっきりしているものだけ）を資料に差し込んで使う
      4) 1 記事の問題は数を絞り、並びを入れ替えたものを主にする（読み取りの基本は保つ）

ラベル（覚えさせる出力）の決め方は、reader_train.py の target_chunk と同じ（文字列と ID の照合だけ。人が内容を見て決めることも、
ほかの LLM に決めさせることもしない）。記録には集計値だけを書く（質問・回答・資料の中身は書かない）。
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_common as lc  # noqa: E402
import reader_train as rt  # noqa: E402     ラベルの決め方・プロンプトの読み込み・確かめの生成設定は、これまでの回答モデルと同じものを使う

MH_DEV_TENTHS = 2             # 複数記事の問題のうち、学習に使わずに確かめる問題の割合（q_id のハッシュ値を 10 で割った余りがこれ未満）
N_SA_TRAIN = 2200             # 1 記事の問題から作る学習の例の数（reader_v1・v2 は 2,152 例で、本番 +19〜20 点だった）
N_SA_DEV = 150                # 1 記事の問題から作る確かめ用の例の数（学習の例に使わなかった問題から。本番の並びに置き直したもの）
SA_PROD_FRAC = 0.15           # 1 記事の問題の学習の例のうち、本番の並びに置き直すものの割合（残りは並びを入れ替える）
SA_K_CHOICES = (5, 5, 4)      # 並びを入れ替える 1 記事の例で選ぶ資料の数（reader_v3 と同じ）
# run009 の資料の並び（1 段階目の 1〜3 位 → 2 段階目の 1・2 位）を、本番（run047）の並び
# （2 段階目の 1 位 → 1 段階目の 1 位 → 1 段階目の 2 位 → 2 段階目の 2 位 → 1 段階目の 3 位）に置き直すときの取り出し順
PROD_ORDER = (3, 0, 1, 4, 2)
MAX_GOLD_PER_FACT = 5         # 差し込みに使うのは、根拠チャンクがこの数以下の事実だけ（eval/evalset_builder.py の「あいまい」の基準と同じ）
MAX_INSERT = 2                # 1 つの例に差し込む正解のチャンクの上限
MAX_TOKENS = 3000             # 入力 + 出力のトークン数がこれを超える例は使わない（reader_train.py の train の上限は 3072）
# 複数記事の問題 1 問から作る「答えのチャンクの位置を変えた例」の数（検索で取れた並びのままの 1 例とは別に作る）
#   comp_gold    : たどる問題で、答えのチャンクが検索で取れている（位置を変えて、5 つの位置すべてに 1 回ずつ置く）
#   comp_contains: たどる問題で、正解のチャンクは無いが、答えの語句が書かれた資料がある（ラベルが弱いので控えめに）
#   comp_insert  : たどる問題で、正解のチャンクを差し込んだもの
#   cmp_gold     : 比べる問題で、事実ごとの根拠がそろっている
#   cmp_insert   : 比べる問題で、足りない事実の根拠を差し込んだもの
MOVED_VARIANTS = {"comp_gold": 4, "comp_contains": 1, "comp_insert": 4, "cmp_gold": 1, "cmp_insert": 1}
# 歯止め（これを下回ったら、数時間の学習に進む前に止める）
MIN_MH_TRAIN = 400            # 複数記事の問題の学習の例
MIN_COMP_QUESTIONS = 60       # 学習に使う、たどる問題の数（答えのチャンクが取れているもの + 差し込んだもの）
MIN_MH_DEV = 40               # 複数記事の問題の確かめ用の例


def _hash(text):
    return int(hashlib.sha1(str(text).encode("utf-8")).hexdigest(), 16)


def source_key(q_id):
    """問題集をまたいで同じ問題かを比べるための名前（q_id の先頭の「tq-jh-」「jq-jh-」を除いた部分）"""
    parts = str(q_id).split("-", 2)
    return parts[2] if len(parts) == 3 else str(q_id)


def load_rows(paths):
    """data ノートブックが書き出したファイル（複数可）を読む。同じ q_id は最初の 1 つだけ使う"""
    rows, n_duplicate = {}, 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["q_id"] in rows:
                    n_duplicate += 1
                    continue
                rows[row["q_id"]] = row
    return rows, n_duplicate


def unique_chunks(chunks, k):
    out, seen = [], set()
    for c in chunks or []:
        cid = int(c["chunk_id"])
        if cid not in seen:
            seen.add(cid)
            out.append({"chunk_id": cid, "title": c["title"], "text": c["text"]})
    return out[:k]


def final_hops_of(item):
    """答えの根拠になる事実（問題集の gold.json の final_hops が指すもの）"""
    hops = item.get("hops") or []
    return [hops[i] for i in (item.get("final_hops") or []) if isinstance(i, int) and 0 <= i < len(hops)]


def hop_sets_of(item):
    """答えの根拠になる事実ごとの、根拠チャンクの集合（reader_train.py の build と同じ作り方）"""
    return [set(int(c) for c in (h.get("chunks") or [])) for h in final_hops_of(item)]


def insertable(hop):
    """差し込みに使える事実か: 根拠が「主語の記事のチャンクで、本文に目的語が書かれているもの」（規則 a）で、数が多すぎない"""
    chunks = hop.get("chunks") or []
    return hop.get("rule") == "a" and 1 <= len(chunks) <= MAX_GOLD_PER_FACT


def complete_by_insert(row, item, contexts, store, rng, count, eb):
    """答えの根拠が検索で取れなかった問題に、正解のチャンクを差し込んだ資料を作る。作れなければ None。
    たどる問題（比べる問題以外）: 答えの根拠になる事実の根拠チャンクを 1 件（本文に答えの語句が書かれているものだけ。
                                  問題集の根拠チャンクを決めたときと同じ正規化・照合〔eval/evalset_builder.py〕で確かめる）
    比べる問題: 根拠が資料に無い事実ごとに 1 件ずつ（MAX_INSERT 件まで）
    差し込む分だけ、検索で取れた資料をうしろから外す（根拠のチャンクは外さない）"""
    if item.get("ambiguous"):
        count["insert_skip_ambiguous"] += 1
        return None
    finals = final_hops_of(item)
    if not finals:
        count["insert_skip_no_final"] += 1
        return None
    ids = {c["chunk_id"] for c in contexts}
    comparison = row.get("type") == "comparison"
    wanted = []
    if comparison:
        for hop in finals:
            if ids & set(int(c) for c in (hop.get("chunks") or [])):
                continue
            if not insertable(hop):
                count["insert_skip_rule"] += 1
                return None
            wanted.append(hop)
    else:
        usable = [hop for hop in finals if insertable(hop)]
        if not usable:
            count["insert_skip_rule"] += 1
            return None
        wanted.append(usable[0])
    if not wanted or len(wanted) > MAX_INSERT:
        count["insert_skip_count"] += 1
        return None
    answer_raw = rt.pick_answer(row["answers"])
    answer = eb.norm(answer_raw)       # 和暦を併記した年（1976年〈昭和51年〉など）も、問題集を作ったときと同じようにそろえて比べる
    answer_ok = len(answer) >= eb.MIN_OBJECT_LEN and rt.norm(answer_raw) not in rt.YES_NO
    inserted = []
    for hop in wanted:
        candidates = sorted(int(c) for c in hop["chunks"] if int(c) not in ids)
        rng.shuffle(candidates)
        chosen = None
        for cid in candidates:
            fetched = store.get([cid])[0]
            chunk = {"chunk_id": int(fetched["chunk_id"]), "title": fetched["title"], "text": fetched["text"]}
            # たどる問題では、差し込むチャンクの本文に答えの語句が書かれていることを確かめる（ラベルが確かなものだけを使う）
            if comparison or (answer_ok and eb._contains(eb.norm(chunk["text"]), answer)):
                chosen = chunk
                break
        if chosen is None:
            count["insert_skip_answer_not_in_gold"] += 1
            return None
        inserted.append(chosen)
        ids.add(chosen["chunk_id"])
    protect = set(int(c) for c in (row.get("gold_chunks_final") or []))
    for hop in item.get("hops") or []:
        protect |= set(int(c) for c in (hop.get("chunks") or []))
    keep = list(contexts)
    for _ in inserted:
        if not keep:
            break
        index = next((i for i in range(len(keep) - 1, -1, -1) if keep[i]["chunk_id"] not in protect), len(keep) - 1)
        keep.pop(index)
    return keep + inserted


def move_to(contexts, target_cid, pos, rng):
    """target_cid のチャンクを pos 番目（0 始まり）に置き、ほかのチャンクは並びを入れ替える"""
    target = [c for c in contexts if c["chunk_id"] == target_cid]
    others = [c for c in contexts if c["chunk_id"] != target_cid]
    rng.shuffle(others)
    return others[:pos] + target + others[pos:]


def make_example(row, contexts, hop_sets, prompt_fn, group, family, kind):
    """資料の並び 1 つから、学習・確かめの例を作る。覚えさせる根拠チャンクは reader_train.py の target_chunk で決める
    （資料の順で最初に出てくる正解のチャンク。資料から答えを決められないときは None）"""
    cid, reason = rt.target_chunk(row, contexts, hop_sets)
    if cid is None:
        return None
    return {"q_id": row["q_id"], "prompt": prompt_fn(row["question"], contexts), "contexts": contexts,
            "target": lc.target_text(rt.pick_answer(row["answers"]), cid), "answers": row["answers"],
            "gold_chunks_final": row["gold_chunks_final"], "target_chunk": cid, "reason": reason,
            "group": group, "family": family, "kind": kind, "type": str(row.get("type") or "?"),
            "gold_pos": [c["chunk_id"] for c in contexts].index(cid), "k": len(contexts)}


def mh_examples(row, item, store, prompt_fn, k, is_dev, seed, count, eb):
    """複数記事の問題 1 問から、例を作る。戻り値は例のリスト（作れなければ空）。
    学習用: 検索で取れた並びのままの 1 例（答えの根拠が取れているとき）+ 答えのチャンクの位置を変えた例（MOVED_VARIANTS）
    確かめ用: 検索で取れた並びのままの 1 例（kind = natural）+ 位置を変えた 1 例（kind = moved）。ラベルが弱いもの（contains）は使わない"""
    rng = random.Random("%s|%s" % (seed, row["q_id"]))
    contexts = unique_chunks(row.get("contexts"), k)
    if not contexts:
        count["mh_skip_no_contexts"] += 1
        return []
    hop_sets = hop_sets_of(item)
    comparison = row.get("type") == "comparison"
    cid, reason = rt.target_chunk(row, contexts, hop_sets)
    count["mh_natural/%s/%s" % ("comparison" if comparison else "compositional", reason)] += 1
    out = []
    if cid is not None:
        base = contexts
        family = "cmp_gold" if comparison else ("comp_gold" if reason == "gold" else "comp_contains")
        if is_dev and reason != "gold":
            count["mh_dev_skip_weak_label"] += 1
            return []
        natural = make_example(row, contexts, hop_sets, prompt_fn, "mh", family, "natural")
        if natural is not None:
            out.append(natural)
        positions = [p for p in range(len(base)) if p != [c["chunk_id"] for c in base].index(cid)]
    else:
        base = complete_by_insert(row, item, contexts, store, rng, count, eb)
        if base is None:
            return []
        family = "cmp_insert" if comparison else "comp_insert"
        cid, reason = rt.target_chunk(row, base, hop_sets)
        if cid is None or reason != "gold":
            count["insert_drop_not_gold"] += 1
            return []
        count["mh_inserted/%s" % ("comparison" if comparison else "compositional")] += 1
        positions = list(range(len(base)))
    n_moved = 1 if is_dev else MOVED_VARIANTS[family]
    rng.shuffle(positions)
    seen_orders = {tuple(c["chunk_id"] for c in ex["contexts"]) for ex in out}
    for index in range(n_moved):
        arranged = None
        for _attempt in range(4):              # 同じ並びが出たら、並べ直す
            if comparison:
                candidate = list(base)
                rng.shuffle(candidate)
            else:
                if index >= len(positions):
                    break
                candidate = move_to(base, cid, positions[index], rng)
            if tuple(c["chunk_id"] for c in candidate) not in seen_orders:
                arranged = candidate
                break
        if arranged is None:
            count["mh_moved_skip_same_order"] += 1
            continue
        example = make_example(row, arranged, hop_sets, prompt_fn, "mh", family, "moved")
        if example is None or (is_dev and example["reason"] != "gold"):
            count["mh_moved_skip_no_target"] += 1
            continue
        seen_orders.add(tuple(c["chunk_id"] for c in arranged))
        out.append(example)
    return out


def sa_example(row, prompt_fn, k, prod, rng):
    """1 記事の問題 1 問から、例を 1 つ作る。prod = True: 本番の並びに置き直す。False: 資料の数を選び、並びを入れ替える"""
    contexts = unique_chunks(row.get("contexts"), k)
    if not contexts:
        return None
    if prod:
        if len(contexts) == len(PROD_ORDER):
            contexts = [contexts[i] for i in PROD_ORDER]
        return make_example(row, contexts, None, prompt_fn, "sa", "sa", "sa_prod")
    chosen = contexts[:rng.choice(SA_K_CHOICES)]
    rng.shuffle(chosen)
    example = make_example(row, chosen, None, prompt_fn, "sa", "sa", "sa_shuffle")
    if example is None and len(chosen) < len(contexts):
        # 資料の数を減らして正解のチャンクが外れたときは、全部の資料で並びを入れ替える
        chosen = list(contexts)
        rng.shuffle(chosen)
        example = make_example(row, chosen, None, prompt_fn, "sa", "sa", "sa_shuffle")
    return example


def _percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * fraction))] if values else None


def _histogram(examples):
    """答えのチャンクの位置（1 始まり）ごとの例の数"""
    counter = collections.Counter(int(ex["gold_pos"]) + 1 for ex in examples)
    return {str(pos): counter[pos] for pos in sorted(counter)}


# ---------------------------------------------------------------------
# build: 学習データ（プロンプトと、覚えさせる出力）を作る
# ---------------------------------------------------------------------
def cmd_build(args):
    from transformers import AutoTokenizer
    import evalset_builder as eb          # 正規化と照合は、問題集の根拠チャンクを決めたときと同じ関数を使う（同じフォルダに写してある）
    import lora00_feasibility as feas     # 学習のときと同じ方法でトークン数を数える

    prompt_fn = rt.load_prompt(args.prompt, args.cells_dir)
    gold = {}
    for path in args.mh_gold:             # 複数記事の問題集の正解（評価セットではない）。事実ごとの根拠チャンクを使う
        with open(path, encoding="utf-8") as f:
            for it in json.load(f)["items"]:
                gold.setdefault(it["q_id"], it)
    mh_rows, mh_duplicate = load_rows(args.mh_data)
    sa_all, sa_duplicate = load_rows(args.sa_data)
    # 1 記事の問題の書き出しに入っている JEMHopQA の問題は使わない（同じ問題が、複数記事の問題集のほうに入っている）。
    # その問題の名前は、比べる相手のモデル（reader_v3）が学習で見た問題の印に使う
    seen_by_ref = {source_key(q_id) for q_id, row in sa_all.items() if row.get("source") == "jemhopqa"}
    sa_rows = sorted((row for row in sa_all.values() if row.get("source") != "jemhopqa"), key=lambda r: _hash(r["q_id"]))
    store = lc.ChunkStore(args.local_data)
    tokenizer = AutoTokenizer.from_pretrained(lc.BASE_MODEL, revision=lc.BASE_REVISION)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    count = collections.Counter()
    out = {"train": [], "dev": []}
    tokens = []
    mh_questions = {"train": collections.Counter(), "dev": collections.Counter()}

    def keep(example, split):
        """トークン数を数えて、長すぎなければ採用する。戻り値は採用したか"""
        encoded = feas.encode(tokenizer, example, 10 ** 9, end_id)
        n_tokens = len(encoded[0]) + len(encoded[1])
        if n_tokens > MAX_TOKENS:
            count["drop_too_long"] += 1
            return False
        tokens.append(n_tokens)
        out[split].append(example)
        return True

    # ---- 複数記事の問題 ----
    for n_done, q_id in enumerate(sorted(mh_rows)):
        if n_done % 100 == 0:          # 進み具合（ノートブックが「出力が止まった」とみなさないように、ときどき出力する）
            print("[reader_mh] 複数記事の問題 %d / %d 問" % (n_done, len(mh_rows)), flush=True)
        row, item = mh_rows[q_id], gold.get(q_id)
        if item is None:
            count["mh_skip_no_gold"] += 1
            continue
        split = "dev" if _hash(q_id) % 10 < MH_DEV_TENTHS else "train"
        examples = mh_examples(row, item, store, prompt_fn, args.k, split == "dev", args.seed, count, eb)
        used = 0
        for example in examples:
            example["seen_by_ref"] = source_key(q_id) in seen_by_ref
            used += keep(example, split)
        if used:
            mh_questions[split][examples[0]["family"]] += 1

    # ---- 1 記事の問題（ハッシュ値の順に、学習の例 N_SA_TRAIN → 確かめ用の例 N_SA_DEV の順で取る） ----
    n_sa = {"train": 0, "dev": 0}
    for n_done, row in enumerate(sa_rows):
        if n_done % 1000 == 0:
            print("[reader_mh] 1 記事の問題 %d / %d 問" % (n_done, len(sa_rows)), flush=True)
        if n_sa["train"] < N_SA_TRAIN:
            rng = random.Random("%s|%s" % (args.seed, row["q_id"]))
            example = sa_example(row, prompt_fn, args.k, rng.random() < SA_PROD_FRAC, rng)
            split = "train"
        elif n_sa["dev"] < N_SA_DEV:
            example = sa_example(row, prompt_fn, args.k, True, None)
            if example is not None and example["reason"] != "gold":
                example = None
            split = "dev"
        else:
            break
        if example is None:
            count["sa_skip_no_target/%s" % split] += 1
            continue
        example["seen_by_ref"] = True       # reader_v3 は、この問題集のほぼすべてを学習で見ている
        n_sa[split] += keep(example, split)

    if not out["train"] or not out["dev"]:
        raise RuntimeError("学習の例か、確かめ用の例が 1 つも無い（学習 %d・確かめ %d）" % (len(out["train"]), len(out["dev"])))
    os.makedirs(args.out, exist_ok=True)
    for split, items in out.items():
        with open(os.path.join(args.out, split + ".jsonl"), "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    train_mh = [ex for ex in out["train"] if ex["group"] == "mh"]
    train_sa = [ex for ex in out["train"] if ex["group"] == "sa"]
    dev_mh = [ex for ex in out["dev"] if ex["group"] == "mh"]
    n_comp_questions = mh_questions["train"]["comp_gold"] + mh_questions["train"]["comp_insert"]
    stats = {
        "prompt": args.prompt, "k": args.k, "seed": args.seed,
        "data": [os.path.basename(p) for p in list(args.mh_data) + list(args.sa_data)],
        "mh_data": [os.path.basename(p) for p in args.mh_data], "sa_data": [os.path.basename(p) for p in args.sa_data],
        "mh_questions_in_data": len(mh_rows), "mh_questions_in_gold": len(gold), "mh_duplicate_q_ids": mh_duplicate,
        "sa_rows": len(sa_rows), "sa_jemhop_rows_excluded": len(sa_all) - len(sa_rows), "sa_duplicate_q_ids": sa_duplicate,
        "train": len(out["train"]), "dev": len(out["dev"]),
        "train_mh": len(train_mh), "train_sa": len(train_sa), "mh_share": round(len(train_mh) / max(1, len(out["train"])), 3),
        "train_by_family": dict(collections.Counter(ex["family"] for ex in out["train"])),
        "train_by_kind": dict(collections.Counter(ex["kind"] for ex in out["train"])),
        "train_by_type": dict(collections.Counter(ex["type"] for ex in out["train"])),
        "train_by_reason": dict(collections.Counter(ex["reason"] for ex in out["train"])),
        "train_k_used": dict(collections.Counter(str(ex["k"]) for ex in out["train"])),
        "train_gold_pos": {"all": _histogram(out["train"]), "mh": _histogram(train_mh), "sa": _histogram(train_sa),
                           "mh_natural": _histogram([ex for ex in train_mh if ex["kind"] == "natural"])},
        "mh_train_questions": dict(mh_questions["train"]), "mh_dev_questions": dict(mh_questions["dev"]),
        "mh_train_comp_questions": n_comp_questions,
        "dev_mh": len(dev_mh), "dev_sa": len(out["dev"]) - len(dev_mh),
        "dev_by_group_kind": dict(collections.Counter("%s/%s" % (ex["group"], ex["kind"]) for ex in out["dev"])),
        "dev_mh_by_type_kind": dict(collections.Counter("%s/%s" % (ex["type"], ex["kind"]) for ex in dev_mh)),
        "dev_mh_gold_pos": _histogram(dev_mh),
        "dev_mh_unseen_by_ref": sum(1 for ex in dev_mh if not ex["seen_by_ref"]),
        "counts": dict(count),
        "tokens": {"median": _percentile(tokens, 0.5), "p95": _percentile(tokens, 0.95), "max": max(tokens)},
        "settings": {"MH_DEV_TENTHS": MH_DEV_TENTHS, "N_SA_TRAIN": N_SA_TRAIN, "N_SA_DEV": N_SA_DEV,
                     "SA_PROD_FRAC": SA_PROD_FRAC, "SA_K_CHOICES": list(SA_K_CHOICES), "PROD_ORDER": list(PROD_ORDER),
                     "MAX_GOLD_PER_FACT": MAX_GOLD_PER_FACT, "MAX_INSERT": MAX_INSERT, "MAX_TOKENS": MAX_TOKENS,
                     "MOVED_VARIANTS": MOVED_VARIANTS},
    }
    # 歯止め: 学習データが想定と大きく違ったら、数時間の学習に進む前に止める。集計（build.json）は先に書いておく
    problems = []
    if len(train_mh) < MIN_MH_TRAIN:
        problems.append("複数記事の問題の学習の例が %d（%d 以上が必要）" % (len(train_mh), MIN_MH_TRAIN))
    if n_comp_questions < MIN_COMP_QUESTIONS:
        problems.append("学習に使える、たどる問題が %d 問（%d 問以上が必要）" % (n_comp_questions, MIN_COMP_QUESTIONS))
    if len(train_sa) < 0.9 * N_SA_TRAIN:
        problems.append("1 記事の問題の学習の例が %d（%d 以上が必要）" % (len(train_sa), int(0.9 * N_SA_TRAIN)))
    if len(dev_mh) < MIN_MH_DEV:
        problems.append("複数記事の問題の確かめ用の例が %d（%d 以上が必要）" % (len(dev_mh), MIN_MH_DEV))
    # 件数は足りていても、入力の形が想定と違うと黙って別のデータになる 2 か所（読むだけのレビューの指摘。2026-11-18）
    if not any(key.startswith("mh_inserted/") for key in count):
        problems.append("正解のチャンクを差し込んだ例が 1 つも無い（差し込みの条件が、問題集の根拠の形と合っていない疑い）")
    if not seen_by_ref:
        problems.append("1 記事の問題の書き出しに、JEMHopQA の問題（source が jemhopqa の行）が 1 つも無い"
                        "（確かめ用に取り分けた問題が、学習の例に混ざる疑い）")
    stats["guard_problems"] = problems
    lc.write_json(os.path.join(args.out, "build.json"), stats)
    print("[reader_mh] 学習の例 %d（複数記事 %d・1 記事 %d）・確かめ用の例 %d（複数記事 %d）。複数記事の例の内訳: %s"
          % (len(out["train"]), len(train_mh), len(train_sa), len(out["dev"]), len(dev_mh),
             dict(collections.Counter(ex["family"] for ex in train_mh))), flush=True)
    if problems:
        raise RuntimeError("学習データが想定と違うので、学習に進まない: " + " / ".join(problems))


# ---------------------------------------------------------------------
# evaldev: 学習に使わなかった問題で、根拠の一致と回答の一致を数える（答えのチャンクの位置ごとにも）
# ---------------------------------------------------------------------
def groups_of(row):
    """確かめ用の例 1 つが入る集計の区分"""
    group, kind, qtype = str(row.get("group")), str(row.get("kind")), str(row.get("type"))
    out = ["all", group, "%s/%s" % (group, kind)]
    if group == "mh":
        pos = int(row.get("gold_pos", 0)) + 1
        out += ["mh/%s" % qtype, "mh/%s/%s" % (qtype, kind), "mh/pos%d" % pos, "mh/%s/pos%d" % (kind, pos)]
        if not row.get("seen_by_ref"):
            out += ["mh_unseen", "mh_unseen/%s" % kind, "mh_unseen/%s/%s" % (qtype, kind)]
    return out


def cmd_evaldev(args):
    """学習に使わなかった問題（dev）に、配布ノートブックと同じ使い方の vLLM で答えさせる（集計だけを記録）。
    1 回のプロセスで起動する vLLM は 1 つだけ。--model-path が無ければ、統合したモデル（<dir>/merged）を使う。
    --model-path には、Hugging Face のリポジトリ（比べる相手のモデル。--revision でコミットを指定）か、フォルダを渡す"""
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
    if args.model_path:
        model_path, kwargs = args.model_path, ({"revision": args.revision} if args.revision else {})
    else:
        model_path, kwargs = os.path.join(args.dir, "merged"), {}
    llm = LLM(model=model_path, dtype="float16", max_model_len=8192, gpu_memory_utilization=0.5,
              enforce_eager=True, seed=42, limit_mm_per_prompt={"image": 0, "video": 0}, **kwargs)
    params = [SamplingParams(seed=42, **rt.EVAL_SAMPLING,
                             structured_outputs=StructuredOutputsParams(json=lc.answer_schema(r["contexts"])))
              for r in rows]
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], params, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False})
    names = ("ans_em", "chunk_final", "chunk_target", "pick_first")
    counts = collections.defaultdict(lambda: dict.fromkeys(("n",) + names, 0))
    for o, r in zip(outs, rows):
        answer, cid = lc.parse_answer(o.outputs[0].text)
        hit = {"ans_em": bool(rt.norm(answer)) and rt.norm(answer) in {rt.norm(a) for a in r["answers"]},
               "chunk_final": cid is not None and cid in set(r["gold_chunks_final"]),
               "chunk_target": cid is not None and cid == r["target_chunk"],
               "pick_first": cid is not None and bool(r["contexts"]) and cid == r["contexts"][0]["chunk_id"]}
        for group in groups_of(r):
            counts[group]["n"] += 1
            for name in names:
                counts[group][name] += bool(hit[name])
    result = {"label": args.label, "model": args.model_path or "merged", "revision": args.revision or None,
              "n": len(rows), "sampling": rt.EVAL_SAMPLING, "groups": {}}
    for group, c in sorted(counts.items()):
        n = max(1, c["n"])
        result["groups"][group] = dict({"n": c["n"]}, **{name: round(c[name] / n, 3) for name in names},
                                       score_em_final=round(0.5 * (c["ans_em"] + c["chunk_final"]) / n, 3))
    lc.write_json(os.path.join(args.dir, "evaldev_%s.json" % args.label), result)
    headline = {}
    for group in ("mh/natural", "mh/moved", "mh_unseen/natural", "sa"):
        g = result["groups"].get(group)
        if g:
            key = group.replace("/", "_")
            headline.update({key + "_n": g["n"], key + "_score": g["score_em_final"], key + "_chunk": g["chunk_final"],
                             key + "_pick_first": g["pick_first"]})
    log.note("reader_mh_evaldev", ok=True, label=args.label, n=len(rows), **headline)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--mh-data", nargs="+", required=True)   # 複数記事の問題集を、本番と同じ検索にかけた書き出し（data ノートブック）
    p.add_argument("--mh-gold", nargs="+", required=True)   # その問題集の gold.json（事実ごとの根拠チャンク）
    p.add_argument("--sa-data", nargs="+", required=True)   # 1 記事の問題を検索にかけた書き出し（reader_v3 の学習に使ったもの）
    p.add_argument("--local-data", default="/content/rag_data")   # 配布チャンクの置き場所（ノートブックが先に取得しておく）
    p.add_argument("--prompt", choices=sorted(rt.PROMPT_FILES), default="p3y")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cells-dir", default=os.path.join(os.path.dirname(HERE), "_tools", "cells"))
    p = sub.add_parser("evaldev")
    p.add_argument("--dir", required=True)
    p.add_argument("--label", required=True)                # 結果のファイル名に付ける名前（evaldev_<label>.json）
    p.add_argument("--model-path", default="")              # 空なら <dir>/merged。Hugging Face のリポジトリか、フォルダ
    p.add_argument("--revision", default="")
    p.add_argument("--log", default="")
    args = parser.parse_args()
    {"build": cmd_build, "evaldev": cmd_evaldev}[args.cmd](args)


if __name__ == "__main__":
    main()
