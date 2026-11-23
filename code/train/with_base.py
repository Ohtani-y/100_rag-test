# -*- coding: utf-8 -*-
"""学習を始めるモデル（土台）を、学習前の Qwen3.5-0.8B から、その派生モデル（これまでに学習した開発モデル）に替えて、
学習用のスクリプトを動かす。Colab 上でだけ実行する（手元では実行しない。ルール 6.2）。

    python -B with_base.py <repo_id> <revision> <script.py> [script の引数 ...]

このプロセスの中で、lora_common.py の BASE_MODEL・BASE_REVISION だけを <repo_id>・<revision> に差し替えてから、
<script.py> を __main__ として動かす。reader_train.py・lora00_feasibility.py・remerge.py は、モデル・トークナイザを読み込むときに
lc.BASE_MODEL・lc.BASE_REVISION を見るので、
  - reader_train.py の train は、<repo_id> の重みに LoRA を付けて学習する
  - remerge.py は、<repo_id> の重みに LoRA を fp16 で統合して、Hugging Face に置く
になる。ファイルは書き換えない（学習前のモデルから学習した reader_v1〜v4・judge_v1 のノートブックは、これまでどおり動く）。
土台にできるのは、Qwen3.5-0.8B と同じ構造の派生モデルだけ（remerge.py が、重みの名前・形が土台と同じかを検査する）。
"""
import os
import re
import runpy
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_common as lc  # noqa: E402


def main():
    if len(sys.argv) < 4:
        raise SystemExit("使い方: with_base.py <repo_id> <revision> <script.py> [引数 ...]")
    repo_id, revision, script = sys.argv[1], sys.argv[2], sys.argv[3]
    if not re.fullmatch(r"[^/\s]+/[^/\s]+", repo_id) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit("土台のモデルの指定が想定の形でない（リポジトリ名と、コミットの 40 桁のはず）: %r %r" % (repo_id, revision))
    if not os.path.isfile(script):
        raise SystemExit("動かすスクリプトが無い: %s" % script)
    if os.path.dirname(os.path.abspath(script)) != HERE:
        # スクリプトが別のフォルダの lora_common.py を読み込むと、差し替えが効かないので止める
        raise SystemExit("動かすスクリプトは、with_base.py と同じフォルダに置くこと: %s" % script)
    lc.BASE_MODEL, lc.BASE_REVISION = repo_id, revision
    print("[with_base] 土台のモデル: %s（コミット %s）" % (repo_id, revision[:12]), flush=True)
    sys.argv = [script] + sys.argv[4:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
