# -*- coding: utf-8 -*-
"""学習用の問題集（trainq_v1）を、評価に回さなかった問題（eval/pools/）から作る。Colab 上でだけ実行する。

作った問題集は、評価セットと同じ形（eval/sets/trainq_v1/questions.json と gold.json）で置く。
こうしておくと、run ノートブックと同じ検索（配布コード + run の検索の変更）をそのまま流して、
「本番と同じ検索で取れる資料」と正解を組にした学習データを作れる（train/ の data ノートブック）。

- 使う問題: auto-wiki-qa の pool（評価セット autowiki_v1 と記事を分けたもの）と、JEMHopQA の pool
  （評価セット jemhop_v1 に入れなかった train）。評価セットの問題は使わない。
- 選び方: ハッシュ値の順に機械的に選ぶ（auto-wiki-qa は 1 記事 2 問まで）。人が内容を見て選ぶことはしない。
"""
import collections
import hashlib
import json
import os
import re

VERSION = "1.1.0"
SET_NAME = "trainq_v1"
N_AUTOWIKI = 2400              # auto-wiki-qa の pool から選ぶ問題数
MAX_PER_ARTICLE = 2            # auto-wiki-qa の 1 記事あたりの上限（記事の偏りを避ける）
# 学習用の問題集 v2（回答モデル v3 の学習用）。v1 と同じ選び方で数を増やし、いくつかに分けて置く（分けたものを別々の Colab で
# 同時に検索にかけるため）。v1 の問題はすべて含む（同じ順番の先頭なので）。分けたものの名前は trainq_v2_s1 … trainq_v2_s<V2_SHARDS>
V2_PREFIX = "trainq_v2_s"
V2_N_AUTOWIKI = 7200
V2_SHARDS = 4


def _hash(text):
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _select(aw, jh, n_autowiki):
    """pool から問題を選ぶ（auto-wiki-qa はハッシュ値の順に n_autowiki 問まで・1 記事 MAX_PER_ARTICLE 問まで、JEMHopQA は使えるものすべて）。
    戻り値は (問題の一覧〔q_id の重複を除いたもの〕, auto-wiki-qa の数, JEMHopQA の数)"""
    items = []
    rows = sorted(aw["items"], key=lambda r: _hash(r["source_id"]))
    per_article = collections.Counter()
    for r in rows:
        if per_article[r["title"]] >= MAX_PER_ARTICLE:
            continue
        per_article[r["title"]] += 1
        items.append({
            "q_id": "tq-aw-" + re.sub(r"[^0-9A-Za-z_-]", "_", r["source_id"]), "question": r["question"],
            "answers": [r["answer"]], "type": "single", "answer_kind": r["answer_kind"], "short_numeric": False,
            "gold_chunks_final": [r["gold_chunk"]], "gold_chunks_all": sorted(set(r["candidates"])),
            "hops": [{"subject": r["title"], "relation": "", "objects": [r["answer"]], "chunks": [r["gold_chunk"]],
                      "rule": "autowiki"}],
            "final_hops": [0], "source": "auto-wiki-qa", "source_id": r["source_id"]})
        if len(items) >= n_autowiki:
            break
    n_aw = len(items)

    for r in jh["items"]:
        if not (r.get("covered") and not r.get("ambiguous") and r.get("gold_chunks_final")):
            continue
        answers = [r["answer"]]
        if str(r["answer"]).strip().upper() in ("YES", "NO"):
            answers.append("はい" if str(r["answer"]).strip().upper() == "YES" else "いいえ")
        items.append({
            "q_id": "tq-jh-" + re.sub(r"[^0-9A-Za-z_-]", "_", r["source_id"]), "question": r["question"],
            "answers": answers, "type": r["type"], "answer_kind": r["answer_kind"], "short_numeric": False,
            "gold_chunks_final": r["gold_chunks_final"], "gold_chunks_all": r["gold_chunks_all"],
            "hops": [{"subject": h["subject"], "relation": h["relation"], "objects": h["objects"], "chunks": h["chunks"],
                      "rule": h["rule"]} for h in r["hops"]],
            "final_hops": r["final_hops"], "source": "jemhopqa", "source_id": r["source_id"]})
    n_jh = len(items) - n_aw
    if n_jh == 0:
        raise RuntimeError("JEMHopQA の pool から 1 問も選べなかった（pool の形式を確かめること）")
    # 同じ q_id が 2 回入ると、検索のあとの [step6.2 validate] で止まるので、先に除く（最初の 1 つだけを残す）
    seen, unique = set(), []
    for it in items:
        if it["q_id"] in seen:
            continue
        seen.add(it["q_id"])
        unique.append(it)
    return unique, n_aw, n_jh


def build_trainq(eval_dir):
    """問題集を作って保存し、集計を返す。同じ名前で中身が違う問題集がすでにあれば、上書きせずに止まる"""
    aw = _load(os.path.join(eval_dir, "pools", "autowiki_v1_train_pool.json"))
    jh = _load(os.path.join(eval_dir, "pools", "jemhop_v1_train_pool.json"))
    items, n_aw, n_jh = _select(aw, jh, N_AUTOWIKI)

    set_dir = os.path.join(eval_dir, "sets", SET_NAME)
    gold_path, questions_path = os.path.join(set_dir, "gold.json"), os.path.join(set_dir, "questions.json")
    content_sha1 = hashlib.sha1(json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    if os.path.isfile(gold_path):
        old = _load(gold_path)
        if (old.get("meta") or {}).get("content_sha1") != content_sha1:
            raise RuntimeError("問題集 %s はすでにあり、今回作ったものと中身が違う。SET_NAME を新しい名前に変えること" % SET_NAME)
    meta = {"name": SET_NAME, "builder": "trainq_builder", "builder_version": VERSION, "n": len(items),
            "content_sha1": content_sha1, "n_autowiki": n_aw, "n_jemhop": n_jh,
            "sources": {"autowiki_pool": aw["meta"].get("source_revision"), "jemhop_pool": jh["meta"].get("built_at")},
            "purpose": "学習用（評価には使わない）"}
    _write_json(questions_path, [{"q_id": it["q_id"], "question": it["question"]} for it in items])
    if not os.path.isfile(gold_path):
        _write_json(gold_path, {"meta": meta, "items": items})
    return {"set": SET_NAME, "n": len(items), "n_autowiki": n_aw, "n_jemhop": n_jh,
            "by_type": dict(collections.Counter(it["type"] for it in items))}


def is_v2_shard(set_name):
    m = re.fullmatch(re.escape(V2_PREFIX) + r"(\d+)", str(set_name))
    return bool(m) and 1 <= int(m.group(1)) <= V2_SHARDS


def build_trainq_v2_shard(eval_dir, set_name):
    """学習用の問題集 v2 のうち、set_name（trainq_v2_s<番号>）の分だけを作って保存し、集計を返す。
    分けた問題集は、それぞれ別の Colab で同時に作ることがあるので、自分の分のフォルダにだけ書く（全体の選び方は毎回同じ）。
    分け方は、選んだ順の通し番号を V2_SHARDS で割った余り（どの分にも auto-wiki-qa と JEMHopQA が同じくらい入る）"""
    if not is_v2_shard(set_name):
        raise ValueError("学習用の問題集 v2 の名前ではない: %s（%s1 〜 %s%d）" % (set_name, V2_PREFIX, V2_PREFIX, V2_SHARDS))
    shard = int(set_name[len(V2_PREFIX):])
    aw = _load(os.path.join(eval_dir, "pools", "autowiki_v1_train_pool.json"))
    jh = _load(os.path.join(eval_dir, "pools", "jemhop_v1_train_pool.json"))
    all_items, n_aw_all, n_jh_all = _select(aw, jh, V2_N_AUTOWIKI)
    items = [it for i, it in enumerate(all_items) if i % V2_SHARDS == shard - 1]

    set_dir = os.path.join(eval_dir, "sets", set_name)
    gold_path, questions_path = os.path.join(set_dir, "gold.json"), os.path.join(set_dir, "questions.json")
    content_sha1 = hashlib.sha1(json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    if os.path.isfile(gold_path):
        old = _load(gold_path)
        if (old.get("meta") or {}).get("content_sha1") != content_sha1:
            raise RuntimeError("問題集 %s はすでにあり、今回作ったものと中身が違う。V2_PREFIX を新しい名前に変えること" % set_name)
    n_aw = sum(1 for it in items if it["source"] == "auto-wiki-qa")
    meta = {"name": set_name, "builder": "trainq_builder", "builder_version": VERSION, "n": len(items),
            "content_sha1": content_sha1, "n_autowiki": n_aw, "n_jemhop": len(items) - n_aw,
            "shard": shard, "shards": V2_SHARDS, "n_all_shards": len(all_items), "n_autowiki_all": n_aw_all,
            "n_jemhop_all": n_jh_all,
            "sources": {"autowiki_pool": aw["meta"].get("source_revision"), "jemhop_pool": jh["meta"].get("built_at")},
            "purpose": "学習用（評価には使わない）"}
    _write_json(questions_path, [{"q_id": it["q_id"], "question": it["question"]} for it in items])
    if not os.path.isfile(gold_path):
        _write_json(gold_path, {"meta": meta, "items": items})
    return {"set": set_name, "n": len(items), "n_autowiki": n_aw, "n_jemhop": len(items) - n_aw,
            "n_all_shards": len(all_items), "by_type": dict(collections.Counter(it["type"] for it in items))}
