# -*- coding: utf-8 -*-
"""評価セットの作成（LLM講座2 2026 最終課題コンペ用の疑似評価システム）

Google Colab 上で、eval00_build_evalsets.ipynb から呼ぶ。手元（Colab の外）では実行しない。

使用可能データセットの JEMHopQA（2 つの記事の事実をたどる・比べる問題）のうち、配布チャンクだけで答えられる
問題を機械的に選び、根拠になるチャンクの ID を付けて評価セットにする。

- 使うデータ: JEMHopQA（https://github.com/aiishii/JEMHopQA、CC BY-SA 4.0）と配布チャンクだけ。
  配布の質問（questions.json）は取得も読み込みもしない。
- 行う処理: 表記の正規化、文字列の一致による照合、ID のハッシュ値による分割。いずれも機械的な処理で、
  人が内容を見て選ぶことはしない（ルール 6.2）。

根拠チャンクの決め方
    JEMHopQA の各問題には、答えを導く事実が [主語, 関係, [目的語, ...]] の形で付いている（derivations）。
    事実 1 つごとに、根拠チャンクを次の順で決める。
      a) 主語の記事のチャンクで、本文に目的語が書かれているもの
      b) a が 1 つも無いときだけ: 目的語の記事のチャンクで、本文に主語が書かれているもの
    すべての事実に根拠チャンクがある問題だけを評価セットに入れる（配布チャンクで答えられる問題）。

「答えの根拠になる事実」（final）の決め方
    1) 目的語が答えと一致する事実（exact）
    2) 無ければ、目的語と答えの一方が他方を含む事実（contains）
    3) 無ければ、たどる問題（compositional）では最後の事実（last）、比べる問題などではすべての事実（all）
    final の事実の根拠チャンクを「答えが書かれたチャンク」（gold_chunks_final）とする。final の事実のどれかで
    根拠チャンクが MAX_GOLD_PER_FACT 個を超える問題は、根拠があいまいなので評価セットに入れない。

作り直しについて
    問題の ID（q_id）は JEMHopQA の qid から作るので、作り直しても同じ問題は同じ ID になる。
    同じ名前の評価セットがすでにあり、中身が変わる場合は、上書きせずに止まる（過去の疑似スコアと比べられなく
    なるため）。照合の規則を変えたときは EVAL_SET_NAME を変えて、新しい評価セットとして作る。
"""
import collections
import datetime
import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.request

VERSION = "1.2.1"

JEMHOPQA_REPO = "https://github.com/aiishii/JEMHopQA"
# 取得元は「使用可能データセット一覧」に記載の URL（のリポジトリ内のファイル）に限る。ver1.2 は 2025-03 公開の修正版
JEMHOPQA_FILES = {
    "train": "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/train_ver1.2.json",
    "dev": "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/dev_ver1.2.json",
}

EVAL_SET_NAME = "jemhop_v1"
HOLDOUT_TENTHS = 4                # train のうち評価用に回す割合（10 分の 4）。ID のハッシュ値で決まるので、作り直しても変わらない
MAX_GOLD_PER_FACT = 5             # final の事実 1 つの根拠チャンクがこれより多い問題は、根拠があいまいなので評価セットに入れない
MIN_OBJECT_LEN = 2                # これより短い目的語（1 文字など）は、照合に使わない

JST = datetime.timezone(datetime.timedelta(hours=9))
_PAREN_TITLE = re.compile(r"^(.+?)\((.+)\)$")
_ERA_AFTER = re.compile(r"(?<=年)[〈(](?:明治|大正|昭和|平成|令和)(?:元|\d+)年[〉)]")       # 「1976年〈昭和51年〉」→「1976年」
_ERA_BEFORE = re.compile(r"(?:明治|大正|昭和|平成|令和)(?:元|\d+)年[〈(](\d{3,4}年)[〉)]")    # 「昭和51年（1976年）」→「1976年」
YES_NO_ALIASES = {"yes": ["YES", "はい"], "no": ["NO", "いいえ"]}


def norm(text):
    """照合用の正規化: 全角/半角をそろえ、小文字にし、空白・数字の桁区切りを除き、和暦と西暦を併記した年を西暦だけにする。
    数字と数字の間の空白は、別々の数がつながらないように区切り文字に置き換える"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"(?<=\d)\s+(?=\d)", "|", text)
    text = re.sub(r"\s+", "", text)
    text = _ERA_AFTER.sub("", text)
    text = _ERA_BEFORE.sub(r"\1", text)
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)


def _contains(text, needle):
    """text に needle が書かれているか。needle の端が数字のときは、より長い数の一部（1949 や 49.5 の中の 49 など）を除く"""
    if not needle:
        return False
    if not (needle[0].isdigit() or needle[-1].isdigit()):
        return needle in text
    start = 0
    while True:
        i = text.find(needle, start)
        if i < 0:
            return False
        j = i + len(needle)
        left_ok = right_ok = True
        if needle[0].isdigit() and i > 0:
            before = text[i - 1]
            # 直前が数字、または「数字 + 小数点」なら、より長い数の一部
            if before.isdigit() or (before == "." and i > 1 and text[i - 2].isdigit()):
                left_ok = False
        if needle[-1].isdigit() and j < len(text):
            after = text[j]
            # 直後が数字、または「小数点 + 数字」なら、より長い数の一部
            if after.isdigit() or (after == "." and j + 1 < len(text) and text[j + 1].isdigit()):
                right_ok = False
        if left_ok and right_ok:
            return True
        start = i + 1


def _download(url, path, retries=3):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    last = None
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, path)
            return path
        except Exception as e:      # 一時的な通信エラーに備えてやり直す
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("取得できなかった: %s（%s）" % (url, last))


# ---------------------------------------------------------------------
# JEMHopQA の読み込み
# ---------------------------------------------------------------------
def _parse_derivation(raw):
    """{"subject", "relation", "objects"} に直す。想定外の形のものは None"""
    if isinstance(raw, dict):
        subject, relation, objects = raw.get("subject"), raw.get("relation"), raw.get("object", raw.get("objects"))
    elif isinstance(raw, (list, tuple)) and len(raw) >= 3:
        subject, relation, objects = raw[0], raw[1], raw[2]
    else:
        return None
    if isinstance(objects, (list, tuple)):
        objects = [str(o) for o in objects if o is not None and str(o).strip()]
    elif objects is None:
        objects = []
    else:
        objects = [str(objects)]
    if subject is None or not str(subject).strip() or not objects:
        return None
    return {"subject": str(subject), "relation": str(relation), "objects": objects}


def load_jemhopqa(path, split):
    with open(path, encoding="utf-8-sig") as f:      # 先頭に BOM があっても読めるようにする
        text = f.read()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.split("\n") if line.strip()]     # JSON Lines の場合
    if isinstance(rows, dict):
        rows = rows.get("data") or rows.get("questions") or list(rows.values())
    items, skipped = [], collections.Counter()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            skipped["not_a_record"] += 1
            continue
        question, answer = row.get("question"), row.get("answer")
        if not isinstance(question, str) or not question.strip() or answer is None or not str(answer).strip():
            skipped["no_question_or_answer"] += 1
            continue
        raw_derivations = row.get("derivations") or []
        derivations = [_parse_derivation(raw) for raw in raw_derivations]
        if not derivations:
            skipped["no_derivations"] += 1
            continue
        if any(d is None for d in derivations):       # 事実が 1 つでも読めない問題は、問題ごと使わない
            skipped["bad_derivation"] += 1
            continue
        items.append({
            "source_id": str(row.get("qid") or row.get("id") or "%s-%d" % (split, index)),
            "split": split,
            "type": str(row.get("type") or "?"),
            "question": question.strip(),
            "answer": str(answer).strip(),
            "derivations": derivations,
            "time_dependent": bool(row.get("time_dependent", False)),
        })
    schema = collections.Counter(key for row in rows if isinstance(row, dict) for key in row)
    return items, {"rows": len(rows), "usable": len(items), "skipped": dict(skipped), "field_counts": dict(schema)}


# ---------------------------------------------------------------------
# 配布チャンクの走査
# ---------------------------------------------------------------------
def scan_chunks(chunks_dir, wanted_names):
    """全チャンクを 1 回走査し、記事タイトル → chunk_id の表と、必要な記事の本文（正規化済み）を返す。

    wanted_names: 本文が必要な記事の名前（正規化済み）。タイトルそのもののほか、
                  「佐藤健 (俳優)」のようなタイトルの、かっこの前の部分でも一致とみなす。
    """
    title_chunks = collections.defaultdict(list)     # 正規化したタイトル → chunk_id
    name_titles = collections.defaultdict(set)       # 名前（タイトル、またはかっこの前の部分） → 正規化したタイトル
    wanted_title = {}                                # 正規化したタイトル → 本文を保持するか
    texts = {}                                       # chunk_id → 正規化した本文（必要な記事だけ）
    files = sorted(f for f in os.listdir(chunks_dir) if f.startswith("chunks-") and f.endswith(".jsonl"))
    if not files:
        raise FileNotFoundError("チャンクのファイルがない: %s" % chunks_dir)
    n_chunks = 0
    for name in files:
        with open(os.path.join(chunks_dir, name), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                n_chunks += 1
                title = norm(row["title"])
                cid = int(row["chunk_id"])
                if title not in wanted_title:        # このタイトルを初めて見たとき
                    name_titles[title].add(title)
                    m = _PAREN_TITLE.match(title)
                    base = m.group(1) if m else None
                    if base:
                        name_titles[base].add(title)
                    wanted_title[title] = title in wanted_names or (base is not None and base in wanted_names)
                title_chunks[title].append(cid)
                if wanted_title[title]:
                    texts[cid] = norm(row["text"])
    for ids in title_chunks.values():
        ids.sort()
    return {"title_chunks": dict(title_chunks), "name_titles": {k: sorted(v) for k, v in name_titles.items()},
            "texts": texts, "n_chunks": n_chunks, "n_files": len(files)}


# ---------------------------------------------------------------------
# 根拠チャンクの照合
# ---------------------------------------------------------------------
def _evidence(derivation, corpus):
    """事実 1 つの根拠チャンクを探す。戻り値は (chunk_id のリスト, 使った規則 "a" / "b" / None, 主語の記事があるか)"""
    title_chunks, name_titles, texts = corpus["title_chunks"], corpus["name_titles"], corpus["texts"]
    subject = norm(derivation["subject"])
    objects = [o for o in (norm(x) for x in derivation["objects"]) if len(o) >= MIN_OBJECT_LEN]
    subject_in_corpus = bool(name_titles.get(subject))
    by_a = set()
    for title in name_titles.get(subject, []):                 # a) 主語の記事で、目的語が書かれているチャンク
        for cid in title_chunks[title]:
            text = texts.get(cid, "")
            if any(_contains(text, o) for o in objects):
                by_a.add(cid)
    if by_a:
        return sorted(by_a), "a", subject_in_corpus
    by_b = set()
    if len(subject) >= MIN_OBJECT_LEN:
        for obj in objects:                                    # b) 目的語の記事で、主語が書かれているチャンク
            for title in name_titles.get(obj, []):
                for cid in title_chunks[title]:
                    if _contains(texts.get(cid, ""), subject):
                        by_b.add(cid)
    if by_b:
        return sorted(by_b), "b", subject_in_corpus
    return [], None, subject_in_corpus


def _final_flags(item, answer):
    """どの事実が「答えの根拠」かを決める（モジュール冒頭の 1〜3 の順）。戻り値は (事実ごとの真偽, 決め方の名前)"""
    objects = [[norm(o) for o in d["objects"]] for d in item["derivations"]]
    exact = [answer in objs for objs in objects]
    if any(exact):
        return exact, "exact"
    if answer not in YES_NO_ALIASES and len(answer) >= MIN_OBJECT_LEN:
        contains = [any(len(o) >= MIN_OBJECT_LEN and (answer in o or o in answer) for o in objs) for objs in objects]
        if any(contains):
            return contains, "contains"
    if item["type"] == "compositional":
        return [False] * (len(objects) - 1) + [True], "last"
    return [True] * len(objects), "all"


def _short_numeric(objects):
    """照合に使う目的語が、3 桁以下の数字だけか（「49」など。記事の中の無関係な数にも一致しやすい）"""
    usable = [o for o in (norm(x) for x in objects) if len(o) >= MIN_OBJECT_LEN]
    return bool(usable) and all(o.isdigit() and len(o) <= 3 for o in usable)


def match_item(item, corpus):
    answer = norm(item["answer"])
    hops = []
    for derivation in item["derivations"]:
        chunks, rule, subject_in_corpus = _evidence(derivation, corpus)
        hops.append({"subject": derivation["subject"], "relation": derivation["relation"],
                     "objects": derivation["objects"], "chunks": chunks, "rule": rule,
                     "subject_in_corpus": subject_in_corpus})
    final_flags, final_method = _final_flags(item, answer)
    final_hops = [i for i, is_final in enumerate(final_flags) if is_final]
    gold_final = sorted({cid for i in final_hops for cid in hops[i]["chunks"]})
    gold_all = sorted({cid for hop in hops for cid in hop["chunks"]})
    answers = [item["answer"]]
    for alias in YES_NO_ALIASES.get(answer, []):
        if alias not in answers:
            answers.append(alias)
    if answer in YES_NO_ALIASES:
        answer_kind = "yes_no"                    # はい / いいえ で答える問題
    elif answer in [norm(d["subject"]) for d in item["derivations"]]:
        answer_kind = "choice"                    # 比べている主語のどれかを答える問題
    else:
        answer_kind = "other"
    return {
        "source_id": item["source_id"], "split": item["split"], "type": item["type"], "question": item["question"],
        "answers": answers, "answer_kind": answer_kind, "time_dependent": item["time_dependent"],
        "hops": hops, "final_hops": final_hops, "final_method": final_method,
        "gold_chunks_final": gold_final, "gold_chunks_all": gold_all,
        "covered": all(hop["chunks"] for hop in hops),
        "ambiguous": any(len(hops[i]["chunks"]) > MAX_GOLD_PER_FACT for i in final_hops),
        "all_subjects_in_corpus": all(hop["subject_in_corpus"] for hop in hops),
        # 以下は集計用（どの規則が効いて採用・除外になったかを、件数で確かめるため）
        "short_numeric": any(_short_numeric(hops[i]["objects"]) for i in final_hops),
        "uses_rule_b": any(hop["rule"] == "b" for hop in hops),
        "has_unmatchable_fact": any(not [o for o in hop["objects"] if len(norm(o)) >= MIN_OBJECT_LEN] for hop in hops),
        "max_final_evidence": max([len(hops[i]["chunks"]) for i in final_hops] or [0]),
    }


def _bucket(source_id):
    return int(hashlib.sha1(source_id.encode("utf-8")).hexdigest(), 16) % 10


def _usable(matched):
    return matched["covered"] and not matched["ambiguous"]


def _q_id(source_id):
    return "jh-" + re.sub(r"[^0-9A-Za-z_-]", "_", source_id)


# ---------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------
def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _funnel(rows):
    """問題数が、記事あり → 根拠あり → 採用、と減っていく様子（どこで落ちたか）"""
    covered = [r for r in rows if r["covered"]]
    evidence_sizes = collections.Counter()
    for r in covered:
        n = r["max_final_evidence"]
        evidence_sizes["1" if n <= 1 else "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11+"] += 1
    return {
        "n": len(rows),
        "all_subjects_in_corpus": sum(r["all_subjects_in_corpus"] for r in rows),
        "covered": len(covered),                                   # すべての事実に根拠チャンクがある（規則 b によるものも含む）
        "dropped_ambiguous": sum(r["ambiguous"] for r in covered),
        "usable": sum(_usable(r) for r in rows),
        # どの規則が効いたかの内訳
        "covered_with_all_subjects": sum(r["all_subjects_in_corpus"] for r in covered),
        "covered_using_rule_b": sum(r["uses_rule_b"] for r in covered),
        "has_unmatchable_fact": sum(r["has_unmatchable_fact"] for r in rows),     # 1 文字の目的語しか無い事実がある（必ず根拠なしになる）
        "short_numeric_usable": sum(r["short_numeric"] for r in rows if _usable(r)),
        "short_numeric_dropped": sum(r["short_numeric"] for r in covered if r["ambiguous"]),
        "final_evidence_size": dict(evidence_sizes),               # 根拠ありの問題で、答えの根拠チャンクが最も多い事実のチャンク数
    }


def _split_stats(rows):
    stats = _funnel(rows)
    stats["by_type"] = {name: _funnel([r for r in rows if r["type"] == name]) for name in sorted({r["type"] for r in rows})}
    stats["by_answer_kind"] = {name: _funnel([r for r in rows if r["answer_kind"] == name])
                               for name in sorted({r["answer_kind"] for r in rows})}
    return stats


def build_all(eval_dir, hf_repo, hf_revision="main", local_data="/content/rag_data"):
    """評価セットを作って Drive に保存し、集計（build_report）を返す"""
    os.environ["HF_HUB_DISABLE_XET"] = "1"      # 配布コードの [step1.3 storage] と同じ、ダウンロードが途中で止まる対策
    import huggingface_hub.constants as hf_constants
    hf_constants.HF_HUB_DISABLE_XET = True
    from huggingface_hub import snapshot_download

    t_start = time.time()
    built_at = datetime.datetime.now(JST).isoformat(timespec="seconds")
    os.makedirs(os.path.join(eval_dir, "records", "logs"), exist_ok=True)   # 同時に動く run が別々に作らないよう、先に作っておく

    # 1) 配布チャンクだけを取得する（質問やインデックスは取得しない）
    t0 = time.time()
    snapshot_download(repo_id=hf_repo, repo_type="dataset", revision=hf_revision, local_dir=local_data,
                      allow_patterns=["data/chunks/chunks-*.jsonl"], max_workers=4)
    chunks_dir = os.path.join(local_data, "data", "chunks")
    print("[build] チャンクを取得した（%.0f s）" % (time.time() - t0))

    # 2) JEMHopQA を取得して読み込む
    source_dir = "/content/eval_sources/jemhopqa"
    items, load_stats = [], {}
    for split, url in JEMHOPQA_FILES.items():
        path = _download(url, os.path.join(source_dir, os.path.basename(url)))
        rows, stats = load_jemhopqa(path, split)
        load_stats[split] = dict(stats, url=url)
        print("[build] JEMHopQA %s: %d 件（使える形式のもの %d 件）" % (split, stats["rows"], stats["usable"]))
        if stats["usable"] == 0 or stats["usable"] < 0.9 * stats["rows"]:
            raise RuntimeError("JEMHopQA の %s を想定どおりに読めなかった（形式が違う可能性がある）: %s" % (split, load_stats[split]))
        items.extend(rows)

    # 3) 配布チャンクを走査する（事実の主語・目的語に当たる記事の本文だけを保持する）
    wanted = set()
    for item in items:
        for derivation in item["derivations"]:
            wanted.add(norm(derivation["subject"]))
            wanted.update(norm(o) for o in derivation["objects"])
    t0 = time.time()
    corpus = scan_chunks(chunks_dir, wanted)
    print("[build] チャンク %d 件・記事 %d 件を走査した（%.0f s）。照合用に本文を保持したチャンク: %d 件"
          % (corpus["n_chunks"], len(corpus["title_chunks"]), time.time() - t0, len(corpus["texts"])))

    # 4) 根拠チャンクを照合する
    matched = [match_item(item, corpus) for item in items]
    dev = [m for m in matched if m["split"] == "dev"]
    train = [m for m in matched if m["split"] == "train"]

    # 5) train の一部を評価用に回す（ID のハッシュ値で機械的に分ける。割合は固定）
    holdout = [m for m in train if _bucket(m["source_id"]) < HOLDOUT_TENTHS]
    pool = [m for m in train if _bucket(m["source_id"]) >= HOLDOUT_TENTHS]

    # 6) 評価セットを組み立てる（同じ質問文が重なる場合は最初の 1 つだけを使う）
    gold_items, seen_questions, seen_ids, duplicates = [], set(), set(), 0
    for m in [m for m in dev if _usable(m)] + [m for m in holdout if _usable(m)]:
        key, q_id = norm(m["question"]), _q_id(m["source_id"])
        if key in seen_questions or q_id in seen_ids:
            duplicates += 1
            continue
        seen_questions.add(key)
        seen_ids.add(q_id)
        gold_items.append({
            "q_id": q_id, "question": m["question"], "answers": m["answers"], "type": m["type"],
            "answer_kind": m["answer_kind"], "short_numeric": m["short_numeric"],
            "gold_chunks_final": m["gold_chunks_final"], "gold_chunks_all": m["gold_chunks_all"],
            "hops": [{"subject": h["subject"], "relation": h["relation"], "objects": h["objects"], "chunks": h["chunks"],
                      "rule": h["rule"]} for h in m["hops"]],
            "final_hops": m["final_hops"], "final_method": m["final_method"],
            "source": "jemhopqa", "source_split": m["split"], "source_id": m["source_id"],
            "time_dependent": m["time_dependent"],
        })
    if not gold_items:
        raise RuntimeError("配布チャンクで答えられる問題が 1 つも見つからなかった。照合の規則を見直す必要がある")

    # 7) 同じ名前の評価セットがすでにあるときは、中身が同じ場合だけ先へ進む（違うなら上書きせずに止まる）
    set_dir = os.path.join(eval_dir, "sets", EVAL_SET_NAME)
    gold_path, questions_path = os.path.join(set_dir, "gold.json"), os.path.join(set_dir, "questions.json")
    content_sha1 = hashlib.sha1(json.dumps(gold_items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    already = False
    if os.path.isfile(gold_path):
        with open(gold_path, encoding="utf-8") as f:
            old = json.load(f)
        if (old.get("meta") or {}).get("content_sha1") != content_sha1:
            raise RuntimeError("評価セット %s はすでにあり、今回作ったものと中身が違う。上書きすると過去の疑似スコアと比べられなく"
                               "なるので、evalset_builder.py の EVAL_SET_NAME を新しい名前に変えてから実行すること" % EVAL_SET_NAME)
        already = True
        built_at = (old.get("meta") or {}).get("built_at", built_at)
    meta = {
        "name": EVAL_SET_NAME, "builder_version": VERSION, "built_at": built_at, "n": len(gold_items),
        "content_sha1": content_sha1,
        "source": JEMHOPQA_REPO, "source_files": JEMHOPQA_FILES, "license": "CC BY-SA 4.0",
        "holdout_tenths": HOLDOUT_TENTHS, "max_gold_per_fact": MAX_GOLD_PER_FACT,
        "by_type": dict(collections.Counter(g["type"] for g in gold_items)),
        "by_answer_kind": dict(collections.Counter(g["answer_kind"] for g in gold_items)),
        "by_split": dict(collections.Counter(g["source_split"] for g in gold_items)),
    }
    # 質問ファイルを先に、正解ファイルを最後に書く（途中で止まったときに「正解だけあって質問が無い」状態を残さない）。
    # 正解が同じ中身ですでにある場合も、質問ファイルが無い・食い違うときは書き直す
    questions = [{"q_id": g["q_id"], "question": g["question"]} for g in gold_items]
    rewrite_questions = True
    if already and os.path.isfile(questions_path):
        try:
            with open(questions_path, encoding="utf-8") as f:
                rewrite_questions = json.load(f) != questions
        except Exception:
            rewrite_questions = True
    if rewrite_questions:
        _write_json(questions_path, questions)
    if not already:
        _write_json(gold_path, {"meta": meta, "items": gold_items})

    # 8) 追加学習用に、評価に回さなかった train を残す（学習側は必ずこのファイルだけを使う）。
    #    評価セットと同じ質問文のものは除く
    pool_rows = [{"source_id": m["source_id"], "type": m["type"], "answer_kind": m["answer_kind"], "question": m["question"],
                  "answer": m["answers"][0], "hops": m["hops"], "final_hops": m["final_hops"],
                  "final_method": m["final_method"], "gold_chunks_final": m["gold_chunks_final"],
                  "gold_chunks_all": m["gold_chunks_all"], "covered": m["covered"], "ambiguous": m["ambiguous"],
                  "time_dependent": m["time_dependent"]}
                 for m in pool if norm(m["question"]) not in seen_questions]
    _write_json(os.path.join(eval_dir, "pools", "%s_train_pool.json" % EVAL_SET_NAME),
                {"meta": {"builder_version": VERSION, "built_at": built_at, "n": len(pool_rows),
                          "note": "評価セット %s に入れなかった train（ハッシュ値の下 1 桁が %d 以上）" % (EVAL_SET_NAME, HOLDOUT_TENTHS)},
                 "items": pool_rows})

    final_counts = collections.Counter(len(g["gold_chunks_final"]) for g in gold_items)
    report = {
        "kind": "build_evalset", "builder_version": VERSION, "built_at": built_at, "eval_set": EVAL_SET_NAME,
        "already_existed": already,
        "elapsed_min": round((time.time() - t_start) / 60, 1),
        "corpus": {"n_chunks": corpus["n_chunks"], "n_articles": len(corpus["title_chunks"]), "n_files": corpus["n_files"]},
        "jemhopqa_load": load_stats,
        "dev": _split_stats(dev), "train": _split_stats(train),
        "train_holdout": _split_stats(holdout), "train_pool": _split_stats(pool),
        "holdout_tenths": HOLDOUT_TENTHS, "duplicates_removed": duplicates,
        "eval_set_size": len(gold_items), "eval_set_meta": meta, "train_pool_size": len(pool_rows),
        # 採用した問題の内訳（どの規則で根拠が付いたか、final をどう決めたか）
        "evidence_rule_counts": dict(collections.Counter(h["rule"] for g in gold_items for h in g["hops"])),
        "final_method_counts": dict(collections.Counter(g["final_method"] for g in gold_items)),
        "final_gold_count_histogram": {str(k): v for k, v in sorted(final_counts.items())},
        "hops_per_question_histogram": {str(k): v for k, v in sorted(
            collections.Counter(len(g["hops"]) for g in gold_items).items())},
        "paths": {"gold": gold_path, "questions": questions_path},
    }
    _write_json(os.path.join(set_dir, "build_report.json"), report)
    _write_json(os.path.join(eval_dir, "records", "build__%s__%s.json"
                             % (EVAL_SET_NAME, datetime.datetime.now(JST).strftime("%Y%m%d-%H%M%S"))), report)
    return report


def print_report(report):
    print("評価セット %s: %d 問（作成 %s、%.1f 分、evalset_builder %s）%s"
          % (report["eval_set"], report["eval_set_size"], report["built_at"], report["elapsed_min"],
             report["builder_version"],
             "。すでに同じ中身のものがあったので、書き直していない" if report.get("already_existed") else ""))
    meta = report["eval_set_meta"]
    print("  種類別:", meta["by_type"], "/ 答えの形:", meta["by_answer_kind"], "/ 出どころ:", meta["by_split"])
    print("  配布チャンク: %d 件・%d 記事" % (report["corpus"]["n_chunks"], report["corpus"]["n_articles"]))
    print("  %-26s %6s %10s %10s %8s %8s" % ("", "問題数", "記事あり", "根拠あり", "あいまい", "採用"))
    for key, label in (("dev", "dev"), ("train", "train 全体"), ("train_holdout", "train→評価用"), ("train_pool", "train→学習用")):
        s = report[key]
        print("  %-26s %6d %10d %10d %8d %8d" % (label, s["n"], s["all_subjects_in_corpus"], s["covered"],
                                               s["dropped_ambiguous"], s["usable"]))
        for group, title in (("by_type", "種類"), ("by_answer_kind", "答えの形")):
            for name, f in s[group].items():
                print("  %-26s %6d %10d %10d %8d %8d" % ("    %s %s" % (title, name), f["n"], f["all_subjects_in_corpus"],
                                                       f["covered"], f["dropped_ambiguous"], f["usable"]))
    for key, label in (("dev", "dev"), ("train", "train 全体")):
        s = report[key]
        print("  %s の内訳: 根拠あり %d のうち、全記事あり %d・規則 b を使用 %d / 照合できない事実がある %d / "
              "短い数字が根拠（採用 %d・あいまいで除外 %d） / 答えの根拠チャンク数の分布 %s"
              % (label, s["covered"], s["covered_with_all_subjects"], s["covered_using_rule_b"], s["has_unmatchable_fact"],
                 s["short_numeric_usable"], s["short_numeric_dropped"], s["final_evidence_size"]))
    print("  評価用に回した train の割合: %d/10 / 追加学習用に残した問題: %d 問" % (report["holdout_tenths"], report["train_pool_size"]))
    print("  根拠の付き方（a = 主語の記事 / b = 目的語の記事）:", report["evidence_rule_counts"],
          "/ 答えの根拠の決め方:", report["final_method_counts"])
    print("  答えが書かれたチャンクの数の分布:", report["final_gold_count_histogram"])
    print("  保存先:", report["paths"]["gold"])
    if report["eval_set_size"] < 60:
        print("  [注意] 問題数が 60 問未満なので、疑似スコアの誤差が大きい（±0.06 以上）。run の疑似評価に進む前に、"
              "この表示の内容を Claude Code に伝えること（評価セットの作り方を見直す）")
