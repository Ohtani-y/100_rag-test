# -*- coding: utf-8 -*-
"""回答モデル reader_v5 の学習データ作りと、学習後の確かめ。Colab 上でだけ実行する（手元では実行しない。ルール 6.2）。

    python -B reader_mh5.py build   （引数は reader_mh.py の build と同じ）
    python -B reader_mh5.py evaldev （引数は reader_mh.py の evaldev と同じ）

reader_v4（reader_mh.py で作った学習データ）は、本番で −9.5 点だった（run053）。原因とみられるのは 2 つ:
  1) 学習の例の 84% で、資料の並びを入れ替えたり、答えのチャンクの位置を動かしたりした（1 記事の問題 2,200 例中 1,890 例・
     複数記事の問題 553 例中 422 例）。資料の 1 番目を根拠に選ぶ癖が消え（jemhop で 1 番目を選んだ質問 66 → 27 問）、本番で多い
     「答えのチャンクが先頭にある質問」で外した（その質問の根拠の一致 0.833 → 0.667）
  2) 学習前のモデルから、1 記事の問題 2,200 例（reader_v3 は 6,457 例）で学習し直した
reader_v5 は reader_v3 から始め（with_base.py。LoRA を reader_v3 の重みに付けて学習し、reader_v3 の重みに統合する）、
次の学習データで続きを学習する。学習データ作りの関数は reader_mh.py のものをそのまま使い、設定と、複数記事の問題の例の作り方だけを変える:
  - 複数記事の問題（JEMHopQA の train のうち評価セットに入れなかったもの）は、いまの本番（run060）と同じ検索・Judge・並びにかけた
    資料のまま使う。答えのチャンクの位置は動かさない（位置を変えた例〔moved〕は作らない）
  - 答えのチャンクが資料に無いたどる問題は、正解のチャンク（根拠がはっきりしているものだけ。reader_mh.py の complete_by_insert と
    同じ条件）を資料の先頭に置く（本番で、Judge が挙げた橋渡し先の記事のチャンクを先頭に置くのと同じ位置。差し込んだ分だけ、
    資料のうしろから外す）。比べる問題には差し込まない
  - 複数記事の学習の例は MH_REPEAT 回ずつ入れる（1 エポックで MH_REPEAT 回見る）
  - 1 記事の問題は reader_v3 の学習データから N_SA_TRAIN 例。SA_PROD_FRAC は本番の並び、残りは並びを入れ替える
    （reader_v3 の学習と同じく、入れ替えは 2 割）
確かめ用の例は、reader_v4 と同じ問題の分け方（q_id のハッシュ値）で、検索で取れた並びのまま（natural）と、正解のチャンクを先頭に
差し込んだもの（inserted_head）。1 記事の問題の確かめ用は、reader_v4 と同じ（本番の並びに置き直したもの）。
ラベル（覚えさせる出力）の決め方は reader_mh.py と同じ（文字列と ID の照合だけ）。記録には集計値だけを書く。
"""
import json
import os
import random
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_common as lc  # noqa: E402
import reader_mh as mh  # noqa: E402
import reader_train as rt  # noqa: E402

N_SA_TRAIN = 1600             # 1 記事の問題から作る学習の例の数（reader_v3 から続きを学習するので、読み取りの基本を保つ分だけ）
SA_PROD_FRAC = 0.8            # そのうち、本番の並びに置き直すものの割合（残りは並びを入れ替える。reader_v3 の学習と同じ 2 割）
MH_REPEAT = 2                 # 複数記事の学習の例を入れる回数
INSERT_AT = 0                 # 正解のチャンクを差し込む位置（0 = 資料の先頭）
# 歯止め（これを下回ったら、学習に進む前に止める）。複数記事の学習の例は MH_REPEAT 回ずつ数える
# MIN_MH_TRAIN は、はじめ 500 にしていた。2026-11-22 01:42 の 1 回目（run060 の資料）で、複数記事の学習の例が 316
# （158 問 × 2。比べる問題は根拠が 2 つともそろう 42 問だけ、たどる問題は 116 問）で止まったので、300 に下げた。
# 例の作り方・ほかの数・提出の基準（README §3 の (v-a)〜(v-e)）は変えない
MIN_MH_TRAIN = 300
MIN_COMP_QUESTIONS = 80
MIN_MH_DEV = 40


def mh_examples_v5(row, item, store, prompt_fn, k, is_dev, seed, count, eb):
    """複数記事の問題 1 問から、例を作る（reader_mh.mh_examples の代わり。引数と戻り値の形は同じ）。
    学習用: 検索で取れた並びのままの例を MH_REPEAT 回（答えの根拠が資料にあるとき）、または、正解のチャンクを先頭に差し込んだ例を
            MH_REPEAT 回（たどる問題で、答えの根拠が資料に無いとき）
    確かめ用: 同じものを 1 回ずつ。ラベルが弱いもの（contains）は使わない"""
    rng = random.Random("%s|%s" % (seed, row["q_id"]))
    contexts = mh.unique_chunks(row.get("contexts"), k)
    if not contexts:
        count["mh_skip_no_contexts"] += 1
        return []
    hop_sets = mh.hop_sets_of(item)
    comparison = row.get("type") == "comparison"
    qtype = "comparison" if comparison else "compositional"
    repeat = 1 if is_dev else MH_REPEAT
    cid, reason = rt.target_chunk(row, contexts, hop_sets)
    count["mh_natural/%s/%s" % (qtype, reason)] += 1
    if cid is not None:
        if is_dev and reason != "gold":
            count["mh_dev_skip_weak_label"] += 1
            return []
        family = "cmp_gold" if comparison else ("comp_gold" if reason == "gold" else "comp_contains")
        example = mh.make_example(row, contexts, hop_sets, prompt_fn, "mh", family, "natural")
        if example is None:
            count["mh_skip_no_target"] += 1
            return []
        count["mh_v5_natural/%s/gold_pos%d" % (qtype, example["gold_pos"] + 1)] += 1
        return [example] * repeat
    if comparison:
        count["mh_skip_absent_comparison"] += 1
        return []
    base = mh.complete_by_insert(row, item, contexts, store, rng, count, eb)
    if base is None:
        return []
    inserted = [c for c in base if c["chunk_id"] not in {x["chunk_id"] for x in contexts}]
    if len(inserted) != 1:
        count["insert_drop_count_not_one"] += 1
        return []
    others = [c for c in base if c["chunk_id"] != inserted[0]["chunk_id"]]
    arranged = others[:INSERT_AT] + inserted + others[INSERT_AT:]
    example = mh.make_example(row, arranged, hop_sets, prompt_fn, "mh", "comp_insert", "inserted_head")
    if example is None or example["reason"] != "gold" or example["target_chunk"] != inserted[0]["chunk_id"]:
        count["insert_drop_not_gold"] += 1
        return []
    count["mh_inserted/%s" % qtype] += 1
    return [example] * repeat


def cmd_build(args):
    """reader_mh.py の build を、reader_v5 の設定で動かす（設定の差し替えはこのプロセスの中だけ。ファイルは書き換えない）"""
    mh.N_SA_TRAIN = N_SA_TRAIN
    mh.SA_PROD_FRAC = SA_PROD_FRAC
    mh.MOVED_VARIANTS = {name: 0 for name in mh.MOVED_VARIANTS}      # build.json に残る設定の控え（この関数では使わない）
    mh.MIN_MH_TRAIN = MIN_MH_TRAIN
    mh.MIN_COMP_QUESTIONS = MIN_COMP_QUESTIONS
    mh.MIN_MH_DEV = MIN_MH_DEV
    mh.mh_examples = mh_examples_v5
    try:
        mh.cmd_build(args)
    finally:
        # 集計（build.json）に、reader_v5 の作り方の控えを足す（歯止めで止まったときも）
        path = os.path.join(args.out, "build.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                stats = json.load(f)
            stats["builder"] = "reader_mh5"
            stats["v5_settings"] = {"N_SA_TRAIN": N_SA_TRAIN, "SA_PROD_FRAC": SA_PROD_FRAC, "MH_REPEAT": MH_REPEAT,
                                    "INSERT_AT": INSERT_AT, "MIN_MH_TRAIN": MIN_MH_TRAIN,
                                    "MIN_COMP_QUESTIONS": MIN_COMP_QUESTIONS, "MIN_MH_DEV": MIN_MH_DEV,
                                    "moved_examples": False, "insert_comparison": False}
            lc.write_json(path, stats)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        # 引数は reader_mh.py の build と同じ。build だけ、この関数（reader_v5 の設定）を通す
        import argparse
        parser = argparse.ArgumentParser(prog="reader_mh5.py build")
        parser.add_argument("--mh-data", nargs="+", required=True)
        parser.add_argument("--mh-gold", nargs="+", required=True)
        parser.add_argument("--sa-data", nargs="+", required=True)
        parser.add_argument("--local-data", default="/content/rag_data")
        parser.add_argument("--prompt", choices=sorted(rt.PROMPT_FILES), default="p3y")
        parser.add_argument("--k", type=int, default=5)
        parser.add_argument("--out", required=True)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--cells-dir", default=os.path.join(os.path.dirname(HERE), "_tools", "cells"))
        cmd_build(parser.parse_args(sys.argv[2:]))
        return
    mh.main()      # evaldev は reader_mh.py のまま（統合したモデルと、比べる相手のモデルに、同じ確かめ用の例を答えさせる）


if __name__ == "__main__":
    main()
