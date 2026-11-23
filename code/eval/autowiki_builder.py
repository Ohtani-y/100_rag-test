# -*- coding: utf-8 -*-
"""1 段で答える問題の評価セットと学習用データ（cl-nagoya/auto-wiki-qa から）

Google Colab 上で、eval01_build_autowiki.ipynb から呼ぶ。手元（Colab の外）では実行しない。

使用可能データセット一覧の 2「cl-nagoya/auto-wiki-qa」（日本語 Wikipedia の文章から質問と回答を機械生成したもの）のうち、
生成元の記事が配布チャンクにあり、回答が書かれたチャンクを機械的に 1 つに決められる問題を選ぶ。
JEMHopQA（2 つの事実をたどる問題）の評価セット jemhop_v1 とは別の形の問題で、疑似評価の偏りを確かめるのに使う。
評価に回さなかった記事の問題は、学習用（pools/autowiki_v1_train_pool.json）に残す。

- 使うデータ: auto-wiki-qa（https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa、CC BY-SA 4.0）と配布チャンクだけ。
  配布の質問（questions.json）は取得も読み込みもしない。
- 行う処理: 表記の正規化、文字列の一致による照合、文字 n-gram の重なりの計算、ハッシュ値による分割。
  いずれも規則による機械的な処理で、人が内容を見て選ぶことはしない（ルール 6.2、使用可能データセット一覧「データの扱い」）。

根拠チャンクの決め方
    生成元の記事（タイトルが同じ記事）のチャンクのうち、本文に回答が書かれているものを候補にする。
    候補ごとに、チャンクの文字 n-gram のうち生成元の文章（text）にもあるものの割合（重なり）を計算し、
    最も重なるチャンクを根拠チャンクとする。重なりが MIN_OVERLAP 未満のもの（生成元の文章が配布チャンクに無い）と、
    1 位と 2 位の差が MIN_MARGIN 未満のもの（根拠があいまい）は使わない。

評価用と学習用の分け方
    記事タイトルのハッシュ値で記事ごとに分ける（同じ記事の問題が評価と学習の両方に入らないように）。
    評価セットは 1 記事 1 問まで、問題のハッシュ値の順に EVAL_SIZE 問。作り直しても同じ問題になる。
"""
import collections
import datetime
import hashlib
import json
import os
import re
import time

import evalset_builder as eb

VERSION = "1.0.0"
EVAL_SET_NAME = "autowiki_v1"
SOURCE_REPO = "cl-nagoya/auto-wiki-qa"      # 取得元は「使用可能データセット一覧」に記載のこのリポジトリに限る
SOURCE_DIR = "/content/eval_sources/auto-wiki-qa"

EVAL_SIZE = 300               # 評価セットの問題数
EVAL_ARTICLE_PERCENT = 2      # 記事タイトルのハッシュ値で評価用に回す記事の割合（%）。残りの記事は学習用
MAX_ANSWER_LEN = 30           # 正規化後の回答の長さの上限（短答の問題だけを使う）
MIN_QUERY_LEN, MAX_QUERY_LEN = 8, 150
NGRAM = 5                     # 重なりの計算に使う文字 n-gram の長さ
MIN_OVERLAP = 0.3             # 根拠チャンクと生成元の文章の重なりの下限
MIN_MARGIN = 0.15             # 候補が複数あるときの、1 位と 2 位の重なりの差の下限

JST = datetime.timezone(datetime.timedelta(hours=9))


def _grams(text):
    return {text[i:i + NGRAM] for i in range(max(0, len(text) - NGRAM + 1))}


def _hash(text, mod=None):
    h = int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)
    return h % mod if mod else h


def _answer_kind(answer_norm):
    if re.fullmatch(r"[0-9.]+", answer_norm):
        return "number"
    if re.search(r"\d+年|\d+月|\d+日", answer_norm):
        return "date"
    if re.search(r"\d", answer_norm):
        return "with_digit"
    return "other"


def scan_all_chunks(chunks_dir):
    """全チャンクを 1 回走査し、記事タイトル（正規化済み）→ chunk_id の表と、全チャンクの本文（正規化済み）を返す"""
    title_chunks = collections.defaultdict(list)
    texts = {}
    files = sorted(f for f in os.listdir(chunks_dir) if f.startswith("chunks-") and f.endswith(".jsonl"))
    if not files:
        raise FileNotFoundError("チャンクのファイルがない: %s" % chunks_dir)
    for name in files:
        with open(os.path.join(chunks_dir, name), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                cid = int(row["chunk_id"])
                title_chunks[eb.norm(row["title"])].append(cid)
                texts[cid] = eb.norm(row["text"])
    for ids in title_chunks.values():
        ids.sort()
    return dict(title_chunks), texts, len(files)


def _download_source():
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import huggingface_hub.constants as hf_constants
    hf_constants.HF_HUB_DISABLE_XET = True
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().dataset_info(SOURCE_REPO).sha
    snapshot_download(repo_id=SOURCE_REPO, repo_type="dataset", revision=sha, local_dir=SOURCE_DIR,
                      allow_patterns=["data/*.parquet"], max_workers=4)
    files = sorted(os.path.join(root, f) for root, _, names in os.walk(os.path.join(SOURCE_DIR, "data"))
                   for f in names if f.endswith(".parquet"))
    if not files:
        raise FileNotFoundError("auto-wiki-qa の parquet ファイルが取得できなかった")
    return sha, files


def match_rows(files, title_chunks, texts):
    """auto-wiki-qa の行を、配布チャンクの根拠チャンクに照合する。戻り値は (使える行, 除外の理由ごとの件数, 読んだ行数)"""
    import pyarrow.parquet as pq
    drops = collections.Counter()
    matched, n_rows, seen_queries = [], 0, set()
    for path in files:
        table = pq.read_table(path, columns=["passage_id", "query", "answer", "text", "title"])
        cols = {name: table.column(name).to_pylist() for name in ("passage_id", "query", "answer", "text", "title")}
        del table
        for pid, query, answer, text, title in zip(cols["passage_id"], cols["query"], cols["answer"], cols["text"],
                                                   cols["title"]):
            n_rows += 1
            nt = eb.norm(title or "")
            ids = title_chunks.get(nt)
            if not ids:
                drops["article_not_in_corpus"] += 1
                continue
            query, answer = (query or "").strip(), (answer or "").strip()
            na, nq = eb.norm(answer), eb.norm(query)
            if not (1 <= len(na) <= MAX_ANSWER_LEN):
                drops["answer_length"] += 1
                continue
            if not (MIN_QUERY_LEN <= len(query) <= MAX_QUERY_LEN):
                drops["query_length"] += 1
                continue
            if na in nq:
                drops["answer_in_query"] += 1
                continue
            if nq in seen_queries:
                drops["duplicate_query"] += 1
                continue
            candidates = [cid for cid in ids if eb._contains(texts[cid], na)]
            if not candidates:
                drops["answer_not_in_article"] += 1
                continue
            pgrams = _grams(eb.norm(text or ""))
            scored = []
            for cid in candidates:
                g = _grams(texts[cid])
                scored.append((len(g & pgrams) / len(g) if g else 0.0, cid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            best, gold = scored[0]
            margin = best - scored[1][0] if len(scored) > 1 else 1.0
            if best < MIN_OVERLAP:
                drops["low_overlap"] += 1
                continue
            if margin < MIN_MARGIN:
                drops["ambiguous"] += 1
                continue
            seen_queries.add(nq)
            matched.append({"passage_id": int(pid), "question": query, "answer": answer, "title": title,
                            "title_norm": nt, "gold_chunk": gold, "candidates": candidates,
                            "overlap": round(best, 3), "margin": round(margin, 3), "answer_kind": _answer_kind(na),
                            "short_numeric": na.isdigit() and len(na) <= 3,
                            "source_id": "%d:%s" % (int(pid), hashlib.sha1(query.encode("utf-8")).hexdigest()[:12])})
        del cols
    return matched, drops, n_rows


def _gold_item(m):
    return {
        "q_id": "aw-" + re.sub(r"[^0-9A-Za-z_-]", "_", m["source_id"]),
        "question": m["question"], "answers": [m["answer"]], "type": "single", "answer_kind": m["answer_kind"],
        "short_numeric": m["short_numeric"],
        "gold_chunks_final": [m["gold_chunk"]], "gold_chunks_all": sorted(set(m["candidates"])),
        "hops": [{"subject": m["title"], "relation": "", "objects": [m["answer"]], "chunks": [m["gold_chunk"]],
                  "rule": "autowiki"}],
        "final_hops": [0], "final_method": "overlap",
        "source": "auto-wiki-qa", "source_split": "train", "source_id": m["source_id"], "time_dependent": False,
    }


def _hist(values, edges):
    out = collections.Counter()
    for v in values:
        for lo, hi, name in edges:
            if lo <= v <= hi:
                out[name] += 1
                break
    return dict(out)


def build_autowiki(eval_dir, local_data="/content/rag_data", chunks_ready=False, hf_repo=None, hf_revision="main"):
    """評価セット autowiki_v1 と学習用の pool を作って Drive に保存し、集計（build_report）を返す"""
    t_start = time.time()
    built_at = datetime.datetime.now(JST).isoformat(timespec="seconds")
    if not chunks_ready:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        import huggingface_hub.constants as hf_constants
        hf_constants.HF_HUB_DISABLE_XET = True
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=hf_repo, repo_type="dataset", revision=hf_revision, local_dir=local_data,
                          allow_patterns=["data/chunks/chunks-*.jsonl"], max_workers=4)
    t0 = time.time()
    title_chunks, texts, n_files = scan_all_chunks(os.path.join(local_data, "data", "chunks"))
    print("[autowiki] チャンク %d 件・記事 %d 件を走査した（%.0f s）" % (len(texts), len(title_chunks), time.time() - t0))

    t0 = time.time()
    sha, files = _download_source()
    print("[autowiki] auto-wiki-qa を取得した（%d ファイル、%.0f s、revision %s）" % (len(files), time.time() - t0, sha[:12]))
    t0 = time.time()
    matched, drops, n_rows = match_rows(files, title_chunks, texts)
    print("[autowiki] %d 行のうち %d 行を照合できた（%.0f s）" % (n_rows, len(matched), time.time() - t0))
    del texts

    # 記事ごとに、評価用と学習用に分ける
    eval_rows, pool_rows = [], []
    for m in matched:
        (eval_rows if _hash(m["title_norm"], 100) < EVAL_ARTICLE_PERCENT else pool_rows).append(m)
    eval_rows.sort(key=lambda m: _hash(m["source_id"]))
    picked, used_articles = [], set()
    for m in eval_rows:
        if m["title_norm"] in used_articles:
            continue
        used_articles.add(m["title_norm"])
        picked.append(m)
        if len(picked) >= EVAL_SIZE:
            break
    if len(picked) < 100:
        raise RuntimeError("評価セットに使える問題が %d 問しか無い（照合の規則を見直す必要がある）" % len(picked))
    gold_items = [_gold_item(m) for m in picked]

    set_dir = os.path.join(eval_dir, "sets", EVAL_SET_NAME)
    gold_path, questions_path = os.path.join(set_dir, "gold.json"), os.path.join(set_dir, "questions.json")
    content_sha1 = hashlib.sha1(json.dumps(gold_items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    already = False
    if os.path.isfile(gold_path):
        with open(gold_path, encoding="utf-8") as f:
            old = json.load(f)
        if (old.get("meta") or {}).get("content_sha1") != content_sha1:
            raise RuntimeError("評価セット %s はすでにあり、今回作ったものと中身が違う。上書きすると過去の疑似スコアと比べられなく"
                               "なるので、EVAL_SET_NAME を新しい名前に変えてから実行すること" % EVAL_SET_NAME)
        already = True
        built_at = (old.get("meta") or {}).get("built_at", built_at)
    meta = {
        "name": EVAL_SET_NAME, "builder": "autowiki_builder", "builder_version": VERSION, "built_at": built_at,
        "n": len(gold_items), "content_sha1": content_sha1, "source": SOURCE_REPO, "source_revision": sha,
        "license": "CC BY-SA 4.0", "eval_article_percent": EVAL_ARTICLE_PERCENT,
        "rules": {"max_answer_len": MAX_ANSWER_LEN, "query_len": [MIN_QUERY_LEN, MAX_QUERY_LEN], "ngram": NGRAM,
                  "min_overlap": MIN_OVERLAP, "min_margin": MIN_MARGIN},
        "by_type": dict(collections.Counter(g["type"] for g in gold_items)),
        "by_answer_kind": dict(collections.Counter(g["answer_kind"] for g in gold_items)),
        "by_split": {"train": len(gold_items)},
    }
    questions = [{"q_id": g["q_id"], "question": g["question"]} for g in gold_items]
    eb._write_json(questions_path, questions)          # 質問ファイルを先に、正解ファイルを最後に書く
    if not already:
        eb._write_json(gold_path, {"meta": meta, "items": gold_items})

    pool_items = [{k: m[k] for k in ("source_id", "question", "answer", "title", "gold_chunk", "candidates", "overlap",
                                     "margin", "answer_kind")} for m in pool_rows]
    eb._write_json(os.path.join(eval_dir, "pools", "%s_train_pool.json" % EVAL_SET_NAME),
                   {"meta": {"builder": "autowiki_builder", "builder_version": VERSION, "built_at": built_at,
                             "source_revision": sha, "n": len(pool_items),
                             "note": "評価セット %s に入れなかった記事の問題（記事タイトルのハッシュ値の下 2 桁が %d 以上）"
                                     % (EVAL_SET_NAME, EVAL_ARTICLE_PERCENT)},
                    "items": pool_items})

    lengths = [len(eb.norm(g["answers"][0])) for g in gold_items]
    report = {
        "kind": "build_evalset", "builder": "autowiki_builder", "builder_version": VERSION, "built_at": built_at,
        "eval_set": EVAL_SET_NAME, "already_existed": already, "elapsed_min": round((time.time() - t_start) / 60, 1),
        "corpus": {"n_chunks": sum(len(v) for v in title_chunks.values()), "n_articles": len(title_chunks),
                   "n_files": n_files},
        "source": {"repo": SOURCE_REPO, "revision": sha, "n_files": len(files), "n_rows": n_rows},
        "drops": dict(drops), "matched": len(matched),
        "eval_candidates": len(eval_rows), "eval_set_size": len(gold_items), "train_pool_size": len(pool_items),
        "eval_articles": len(used_articles), "pool_articles": len({m["title_norm"] for m in pool_rows}),
        "eval_set_meta": meta,
        "answer_length_histogram": _hist(lengths, [(1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 20, "11-20"),
                                                   (21, 99, "21+")]),
        "candidates_histogram": _hist([len(m["candidates"]) for m in matched],
                                      [(1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 10 ** 9, "11+")]),
        "overlap_histogram": _hist([m["overlap"] for m in matched],
                                   [(0.0, 0.499, "0.3-0.5"), (0.5, 0.799, "0.5-0.8"), (0.8, 1.0, "0.8-1.0")]),
        "paths": {"gold": gold_path, "questions": questions_path},
    }
    eb._write_json(os.path.join(set_dir, "build_report.json"), report)
    eb._write_json(os.path.join(eval_dir, "records", "build__%s__%s.json"
                                % (EVAL_SET_NAME, datetime.datetime.now(JST).strftime("%Y%m%d-%H%M%S"))), report)
    return report


def print_report(report):
    print("評価セット %s: %d 問（照合できた行 %d / 読んだ行 %d、学習用 %d 問）"
          % (report["eval_set"], report["eval_set_size"], report["matched"], report["source"]["n_rows"],
             report["train_pool_size"]))
    print("除外の理由:", json.dumps(report["drops"], ensure_ascii=False))
    print("回答の長さ:", json.dumps(report["answer_length_histogram"], ensure_ascii=False))
    print("回答の種類:", json.dumps(report["eval_set_meta"]["by_answer_kind"], ensure_ascii=False))
