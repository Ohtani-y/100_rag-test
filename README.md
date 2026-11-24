# 100_rag パッケージ — 最終提出モデル（run061 / 199.5 点）

**2 本立て**: 提出用ノートブックと、モデルを作るためのノートブック群。公開用に [`cs61_publish.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/cs61_publish.ipynb) もある。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/cs61_final.ipynb) ← 提出用 `cs61_final.ipynb` を Colab で開く（下のノートブック名もクリックで Colab が開く）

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

## 運営提供モデルからの変更点

運営が配布したベースライン（BM25 / Ruri などを組み合わせた普通の RAG）に対して、次を変えた。run061 の提出時の記録は 199.5 / 301 点。提出ノートブックは Hugging Face 上の Reader と Judge の最新版を読むため、重みの更新後に同じ点数を再現できる保証はない。

- **検索を 2 段階にした** — 1 回目の検索で見つけた記事のタイトルを手がかりに、もう一度検索して関係記事を増やす
- **Judge で追加検索の手がかりを作る** — `100_rag-judge` が質問と資料を読み、根拠が足りるか、次に調べる対象（`target`）と属性（`slot`）を返す。run061 は対象と属性を追加検索に使う。
- **必要な質問だけ再判定する** — 初回の対象が記事名に対応しないか、質問文にすでに出ている場合に再判定を検討する。追加検索で新しいチャンクが得られたときだけ、資料を入れ替えて Judge にもう一度渡す。
- **資料の並び順を工夫した** — 答えに関係する記事がプロンプトの先頭に来るよう並べ替える
- **回答モデルを自作して追加学習した** — `100_rag-reader`。土台の `Qwen/Qwen3.5-0.8B` を Wikipedia の質問応答データで学習したもの
- **検索の組み合わせを固定した** — BM25 + Ruri の 2 方式で検索 → Ruri で並べ替え → 追加検索と並べ替えを経て 5 チャンクを回答モデルに渡す

## 使い方

### A. すでにモデルがある（HF に 100_rag-reader / 100_rag-judge がある）→ 提出だけ

[`cs61_final.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/cs61_final.ipynb) を Colab で実行 → `submission.json` を提出。**これだけで OK。**

### B. モデルを一から作る → train/ を番号順に実行

`train/` のノートブックを上から順に「すべてのセルを実行」:

| 順 | ファイル | 作るもの |
|---|---|---|
| 1 | [`cs61_build_evalsets.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_build_evalsets.ipynb) | 問題集・答えデータの土台 |
| 2 | [`cs61_build_autowiki.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_build_autowiki.ipynb) | autowiki プール + trainq_v1 問題集 |
| 3〜6 | [`cs61_data_trainq_v2_s1.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_data_trainq_v2_s1.ipynb) / [`cs61_data_trainq_v2_s2.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_data_trainq_v2_s2.ipynb) / [`cs61_data_trainq_v2_s3.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_data_trainq_v2_s3.ipynb) / [`cs61_data_trainq_v2_s4.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_data_trainq_v2_s4.ipynb) | 1 記事問題の学習データ ×4 |
| 7 | [`cs61_data_judgeq_v1.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_data_judgeq_v1.ipynb) | Judge の学習データ |
| 8 | [`cs61_train_100rag_judge.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_train_100rag_judge.ipynb) | **100_rag-judge を学習** |
| 9 | [`cs61_data_judgeq_v1_run060.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_data_judgeq_v1_run060.ipynb) | reader 用データ（100_rag-judge が必要） |
| 10 | [`cs61_train_100rag_reader.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/train/cs61_train_100rag_reader.ipynb) | **100_rag-reader を学習**（土台から一発） |
| 11 | [`cs61_final.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/cs61_final.ipynb) | 提出 |

> 順序の要点: **8（judge）→ 9（run060 データ）→ 10（reader）**。両モデルとも土台 `Qwen/Qwen3.5-0.8B` から一度に学習する。

### C. 公開する → cs61_publish.ipynb

[`cs61_publish.ipynb`](https://colab.research.google.com/github/Ohtani-y/100_rag-test/blob/main/cs61_publish.ipynb) を学習後に実行。HF にモデルカードを作り、GitHub `Ohtani-y/100_rag-test` にコード一式を push、重みを Release に添付する。シークレット `HF_TOKEN` と `GITHUB_TOKEN`（classic PAT・`repo` スコープ）が必要。`PACKAGE_DIR` を実際のフォルダに合わせること。

## 環境

- リポジトリが private なので、Colab で初めて開くときは GitHub へのアクセス許可（private リポジトリを含める）を求められる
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
