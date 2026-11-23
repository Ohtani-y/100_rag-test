# -*- coding: utf-8 -*-
"""S2G-Judge（検索の途中で「いまの資料で確かめられない事実」を挙げるモデル）の学習用の問題集（judgeq_v1）を作る。
Colab 上でだけ実行する。

評価に回さなかった JEMHopQA の train（eval/pools/jemhop_v1_train_pool.json）のうち、答えを導く事実（主語・関係・目的語）が
付いている問題をすべて入れる。配布チャンクに根拠が無い問題も入れる（Judge に覚えさせるのは「いまの資料で確かめられない
最初の事実の、対象と属性」で、これは事実の並びと資料の本文の照合だけで機械的に決まり、根拠が配布チャンクにあるかどうかに
よらないため）。

作った問題集は、評価セットと同じ形（eval/sets/judgeq_v1/questions.json と gold.json）で置く。こうしておくと、run ノートブックと
同じ検索（配布コード + run の検索の変更）をそのまま流して、本番と同じ検索で取れる資料を書き出せる（runs/ の data ノートブック）。

- 使う問題: JEMHopQA の pool（評価セット jemhop_v1 に入れなかった train）だけ。評価セットの問題は使わない。
- 選び方: 機械的（事実が付いている問題をすべて。同じ ID・同じ質問文は最初の 1 つだけ）。人が内容を見て選ぶことはしない。
"""
import collections
import hashlib
import json
import os
import re
import unicodedata

VERSION = "1.0.0"
SET_NAME = "judgeq_v1"


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _flat(text):
    """同じ質問文かどうかを比べるための形（全角/半角・大文字/小文字・空白の違いを無視する）"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)).lower())


def _select(jh):
    """pool から、事実が付いている問題をすべて選ぶ。戻り値は (問題の一覧, 除いた理由ごとの数)"""
    items, seen_ids, seen_questions, skipped = [], set(), set(), collections.Counter()
    for r in jh["items"]:
        hops = r.get("hops") or []
        if not hops:
            skipped["no_hops"] += 1
            continue
        q_id = "jq-jh-" + re.sub(r"[^0-9A-Za-z_-]", "_", str(r["source_id"]))
        key = _flat(r["question"])
        if q_id in seen_ids or key in seen_questions:
            # 同じ q_id が 2 回入ると、検索のあとの [step6.2 validate] で止まるので、先に除く（最初の 1 つだけを残す）
            skipped["duplicate"] += 1
            continue
        seen_ids.add(q_id)
        seen_questions.add(key)
        answers = [r["answer"]]
        if str(r["answer"]).strip().upper() in ("YES", "NO"):
            answers.append("はい" if str(r["answer"]).strip().upper() == "YES" else "いいえ")
        items.append({
            "q_id": q_id, "question": r["question"], "answers": answers, "type": r.get("type"),
            "answer_kind": r.get("answer_kind"), "short_numeric": False,
            "gold_chunks_final": list(r.get("gold_chunks_final") or []), "gold_chunks_all": list(r.get("gold_chunks_all") or []),
            "hops": [{"subject": h["subject"], "relation": h["relation"], "objects": h["objects"],
                      "chunks": list(h.get("chunks") or []), "rule": h.get("rule")} for h in hops],
            "final_hops": list(r.get("final_hops") or []), "covered": bool(r.get("covered")),
            "ambiguous": bool(r.get("ambiguous")), "source": "jemhopqa", "source_id": r["source_id"]})
    return items, skipped


def build_judgeq(eval_dir):
    """問題集を作って保存し、集計を返す。同じ名前で中身が違う問題集がすでにあれば、上書きせずに止まる"""
    jh = _load(os.path.join(eval_dir, "pools", "jemhop_v1_train_pool.json"))
    items, skipped = _select(jh)
    if not items:
        raise RuntimeError("JEMHopQA の pool から 1 問も選べなかった（pool の形式を確かめること）")

    set_dir = os.path.join(eval_dir, "sets", SET_NAME)
    gold_path, questions_path = os.path.join(set_dir, "gold.json"), os.path.join(set_dir, "questions.json")
    content_sha1 = hashlib.sha1(json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    if os.path.isfile(gold_path):
        old = _load(gold_path)
        if (old.get("meta") or {}).get("content_sha1") != content_sha1:
            raise RuntimeError("問題集 %s はすでにあり、今回作ったものと中身が違う。SET_NAME を新しい名前に変えること" % SET_NAME)
    by_type = dict(collections.Counter(str(it["type"]) for it in items))
    counts = {"n": len(items), "covered": sum(it["covered"] for it in items),
              "covered_not_ambiguous": sum(it["covered"] and not it["ambiguous"] for it in items),
              "any_hop_with_chunks": sum(any(h["chunks"] for h in it["hops"]) for it in items),
              "hops_per_question": {str(k): v for k, v in sorted(collections.Counter(len(it["hops"]) for it in items).items())},
              "by_type": by_type, "skipped": dict(skipped)}
    meta = dict({"name": SET_NAME, "builder": "judgeq_builder", "builder_version": VERSION, "content_sha1": content_sha1,
                 "sources": {"jemhop_pool": jh["meta"].get("built_at")},
                 "purpose": "S2G-Judge の学習用（評価には使わない）"}, **counts)
    # 質問ファイルを先に、正解ファイルを最後に書く（途中で止まったときに「正解だけあって質問が無い」状態を残さない）
    _write_json(questions_path, [{"q_id": it["q_id"], "question": it["question"]} for it in items])
    if not os.path.isfile(gold_path):
        _write_json(gold_path, {"meta": meta, "items": items})
    return dict({"set": SET_NAME}, **counts)
