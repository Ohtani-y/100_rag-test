# S2G-Judge（検索の途中で「いまの資料で確かめられない事実」を挙げるモデル）に渡す指示文。
# 学習（train/judge_train.py）と推論（run ノートブックの S2G のセル）で、このファイルの同じ関数を使う（文面を 1 文字も変えないため）。
# 指示文と形式の行だけで、例は入れない（Q&A No.34・43）。
JUDGE_CONTEXT_K = 5            # Judge に見せる資料の数（2 段階目の検索セルの最終順位の上位。回答モデルに渡す資料と同じ組）
JUDGE_CHARS = 400              # 1 チャンクあたり Judge に見せる本文の文字数の上限


def judge_prompt(question, chunks, chars=JUDGE_CHARS):
    blocks = []
    for i, c in enumerate(chunks[:JUDGE_CONTEXT_K], 1):
        blocks.append("[%d] %s\n%s" % (i, c["title"], c["text"][:chars]))
    return (
        "次の質問に答えるために必要な事実のうち、下の資料でまだ確かめられないものを 1 つ挙げてください。\n"
        "質問: " + question + "\n\n"
        "資料:\n" + "\n\n".join(blocks) + "\n\n"
        "規則:\n"
        "- 質問に答えるのに必要な事実を、調べる順に考える。資料で確かめられない最初の事実について、"
        "調べる対象の名前を target、知りたい属性を slot に書き、sufficient を false にする。\n"
        "- 必要な事実がすべて資料で確かめられるときは sufficient を true にし、target と slot には、"
        "答えを直接決める事実の対象の名前と属性を書く。\n"
        "- target には、質問文か資料に書かれている名前をそのまま使う。slot は短い語句にする。\n"
        '出力は JSON だけにする。形式: {"sufficient": 真偽値, "target": "名前", "slot": "属性"}'
    )
