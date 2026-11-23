# 100_rag パッケージ — 最終提出モデル（run061 / 199.5 点）

**2 本立て**: 提出用ノートブックと、モデルを作るためのノートブック群。公開用に `cs61_publish.ipynb` もある。

```
final/
├── cs61_final.ipynb        … 【提出】これを実行して submission.json を出す
├── cs61_publish.ipynb      … 【公開】HF モデルカード + GitHub（コード/重み）を上げる
├── train/                  … 【学習】モデルを作るノートブック（番号順に実行）
│   ├── cs61_build_evalsets.ipynb
│   ├── cs61_build_autowiki.ipynb
│   ├── cs61_data_*.ipynb（6 個）
│   └── cs61_train_*.ipynb（2 個）
├── code/                   … ノートブックが Drive から読む .py
└── README.md
```

## 使い方

### A. すでにモデルがある（HF に 100_rag-reader / 100_rag-judge がある）→ 提出だけ

`cs61_final.ipynb` を Colab で実行 → `submission.json` を提出。**これだけで OK。**

### B. モデルを一から作る → train/ を番号順に実行

`train/` のノートブックを上から順に「すべてのセルを実行」:

| 順 | ファイル | 作るもの |
|---|---|---|
| 1 | `cs61_build_evalsets.ipynb` | 問題集・答えデータの土台 |
| 2 | `cs61_build_autowiki.ipynb` | autowiki プール + trainq_v1 問題集 |
| 3〜6 | `cs61_data_trainq_v2_s1〜s4.ipynb` | 1 記事問題の学習データ ×4 |
| 7 | `cs61_data_judgeq_v1.ipynb` | Judge の学習データ |
| 8 | `cs61_train_100rag_judge.ipynb` | **100_rag-judge を学習** |
| 9 | `cs61_data_judgeq_v1_run060.ipynb` | reader 用データ（100_rag-judge が必要） |
| 10 | `cs61_train_100rag_reader.ipynb` | **100_rag-reader を学習**（土台から一発） |
| 11 | `cs61_final.ipynb` | 提出 |

> 順序の要点: **8（judge）→ 9（run060 データ）→ 10（reader）**。両モデルとも土台 `Qwen/Qwen3.5-0.8B` から一度に学習する。

### C. 公開する → cs61_publish.ipynb

学習後に実行。HF にモデルカードを作り、GitHub `Ohtani-y/100_rag-test` にコード一式を push、重みを Release に添付する。シークレット `HF_TOKEN` と `GITHUB_TOKEN`（classic PAT・`repo` スコープ）が必要。`PACKAGE_DIR` を実際のフォルダに合わせること。

## 環境

- Colab（T4 GPU / バージョン 2026.07）、シークレット `HF_TOKEN`（+公開時は `GITHUB_TOKEN`）、Drive マウント
- `code/` の `.py` を Drive の所定の場所へ置く:
  - `code/train/*.py` → `LLM講座最終コンペ_work/base/train/`
  - `code/eval/*.py` → `LLM講座最終コンペ_work/base/eval/`
  - `code/cells/*.py` → `LLM講座最終コンペ_work/base/_tools/cells/`

## モデル（HF・非公開）

| モデル | リポジトリ | 用途 |
|---|---|---|
| 100_rag-reader | `y-ohtani/100_rag-reader` | 最終回答の生成（土台から一発学習） |
| 100_rag-judge | `y-ohtani/100_rag-judge` | 検索途中の対象判定（土台から一発学習） |

## GitHub

- リポジトリ: `Ohtani-y/100_rag-test`（private）… コード一式（このパッケージ）
- Release: `v1.0.0` … `reader-fp16.zip` / `judge-fp16.zip`（fp16 重み）
