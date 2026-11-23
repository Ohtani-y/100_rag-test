# -*- coding: utf-8 -*-
"""疑似評価システム（LLM講座2 2026 最終課題コンペ用）

Google Colab 上で、run ノートブックから import して使う。手元（Colab の外）では実行しない。

run ノートブックは 1 つの run につき 2 本ある。

    runNNN_*.ipynb         疑似評価用（MODE = "eval"）。使用可能データセットから作った評価セットで採点し、記録を残す
    runNNN_*_submit.ipynb  本番用（MODE = "submit"）。配布の質問で提出ファイルを作る。評価データは一切読み込まない

ノートブックの追加セルから、次を呼ぶ。

    pseudo_eval.start_run(globals(), "eval" か "submit")   # [step1.1 config] の直後
    pseudo_eval.after_retrieval(globals())                 # [step6.2 validate] の直後
    pseudo_eval.finish_run(globals())                      # [step8.1 generation] の直後（疑似評価用だけ）

本番用では、推論の区間（[step7.1] 以降）に追加セルを置かない。本番の実行記録は after_retrieval の時点で書き、
そこでセルの記録（フック）も外すので、推論セルは配布コードだけで動く。

記録は EVAL_DIR/records/ に 1 実行 1 ファイルで保存する（同時に動く Colab が同じファイルに書かないようにするため）。

ルール上の注意（このモジュールが守っていること）
- 本番（submit）では評価データを読まない。質問文・検索結果・回答・エラー文言を記録に書かない。
- 記録（records/）に入れるのは集計値だけ。1 問ごとの内容は評価セットのフォルダに分けて保存する。
- 採点も集計も Colab 上で行う。
"""
import collections
import csv
import datetime
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import time
import traceback
import unicodedata

VERSION = "1.2.1"

# 本番の採点方法は非公開。公開 Q&A のスコア（0.5/301 刻み）から、1 問 = 回答 0.5 点 + 根拠チャンク 0.5 点
# と推定し、これを疑似スコアの既定の定義にしている。本番スコアが集まったら見直す（README 参照）。
HEADLINE_METRIC = "score_em_final"
SCORE_NAMES = ("score_em_final", "score_em_any", "score_contains_final", "score_contains_any", "score_strict", "score_joint")

WIDE_K = 10                 # 疑似評価のとき、検索結果を何件まで取り直して診断・比較に使うか
RECALL_DEPTHS = (1, 2, 3, 5, 10, 20, 50, 100)
ABSTAIN_MARK = "特定できません"
NOT_YET = "未入手"
SETUP_MARK = "/content/.rag_setup_restarted"     # [追加: setup-restart] のセルが書く目印（1 回目の実行の時刻が入る）

_STATE = {}


# =====================================================================
# 1. 文字列の正規化と一致判定
# =====================================================================
_BRACKETS = "「」『』【】〈〉《》〔〕[]()\"'“”‘’`"
_EDGE_PUNCT = "。.、,!?・:;~-"


def normalize_answer(text):
    """回答の表記ゆれを吸収する。全角/半角・空白・かっこ・末尾の句読点・数字の桁区切りを揃える"""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = re.sub(r"\s+", "", s)
    for ch in _BRACKETS:
        s = s.replace(ch, "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return s.strip(_EDGE_PUNCT)


def _char_f1(pred, gold):
    if not pred or not gold:
        return 0.0
    common = collections.Counter(pred) & collections.Counter(gold)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def answer_flags(pred, gold_answers):
    """予測と正解（別表記のリスト）を比べる。
    em: 正規化後に完全一致 / contains: 予測が正解を含む / within: 予測が正解の一部（2 文字以上） / f1: 文字単位の F1
    """
    p = normalize_answer(pred)
    golds = [g for g in (normalize_answer(a) for a in gold_answers) if g]
    if not p or not golds:
        return {"em": False, "contains": False, "within": False, "f1": 0.0}
    return {
        "em": p in golds,
        "contains": any(g in p for g in golds),
        "within": len(p) >= 2 and any(p in g for g in golds),
        "f1": max(_char_f1(p, g) for g in golds),
    }


def selftest():
    """正規化と採点の最小限の自己点検（意味のない文字列だけを使う）。失敗したら例外で止める"""
    assert normalize_answer("  ＡＢ　ｃ１２３ ") == "abc123"
    assert normalize_answer("「ab」。") == "ab"
    assert normalize_answer("1,234,567") == "1234567"
    assert normalize_answer(None) == ""
    f = answer_flags("xxabxx", ["ab"])
    assert f["contains"] and not f["em"] and 0.0 < f["f1"] < 1.0
    assert answer_flags("ab", ["（ａｂ）"])["em"]
    assert not answer_flags("", ["ab"])["em"]
    gold = {"items": [
        {"q_id": "t1", "question": "", "answers": ["ab"], "type": "x", "gold_chunks_final": [5], "gold_chunks_all": [5, 7],
         "hops": [{"chunks": [7]}, {"chunks": [5]}]},
        {"q_id": "t2", "question": "", "answers": ["cd"], "type": "x", "gold_chunks_final": [9], "gold_chunks_all": [9],
         "hops": [{"chunks": [9]}]},
    ]}
    sub = [{"q_id": "t1", "answer": "ab", "chunk": 5}, {"q_id": "t2", "answer": "zz", "chunk": None}]
    res = score_submission(sub, gold, contexts={"t1": [7, 5], "t2": [1]})
    m = res["metrics"]
    assert m["n"] == 2 and abs(m["ans_em"] - 0.5) < 1e-9 and abs(m["chunk_final"] - 0.5) < 1e-9
    assert abs(m["score_em_final"] - 0.5) < 1e-9 and abs(m["score_strict"] - 0.5) < 1e-9
    assert abs(m["ctx_has_final"] - 0.5) < 1e-9 and abs(m["ctx_has_all_hops"] - 0.5) < 1e-9
    part = score_submission(sub[:1], gold, contexts={"t1": [7, 5]}, only_ids={"t1"})["metrics"]
    assert part["n"] == 1 and abs(part["score_em_final"] - 1.0) < 1e-9
    r = recall_at([7, 5, 1], gold["items"][0])
    assert r["final@1"] is False and r["final@2"] is True and r["all_hops@all"] is True
    # 答えの根拠になる事実が 2 つある問題（比べる問題）: 片方の根拠しか資料に無ければ「検索は成功」としない
    both = {"items": [{"q_id": "t3", "question": "", "answers": ["ab"], "type": "y", "gold_chunks_final": [5, 7],
                       "gold_chunks_all": [5, 7], "hops": [{"chunks": [7]}, {"chunks": [5]}], "final_hops": [0, 1]}]}
    one = score_submission([{"q_id": "t3", "answer": "ab", "chunk": 7}], both, contexts={"t3": [7, 1]})["per_question"][0]
    assert one["ctx_has_final"] is True and one["ctx_ok"] is False
    two = score_submission([{"q_id": "t3", "answer": "ab", "chunk": 7}], both, contexts={"t3": [7, 5]})["per_question"][0]
    assert two["ctx_ok"] is True
    return True


# =====================================================================
# 2. 採点
# =====================================================================
def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _stderr(values):
    values = list(values)
    n = len(values)
    if n < 2:
        return 0.0
    mu = sum(values) / n
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (n - 1) / n)


def score_submission(submission, gold, contexts=None, only_ids=None):
    """提出形式の回答リストを評価セットの正解と比べる。

    submission: [{"q_id", "answer", "chunk"}, ...]（run ノートブックの submission.json と同じ形）
    gold      : load_gold() の戻り値
    contexts  : {q_id: [生成モデルに渡した chunk_id, ...]}（省略可。検索の成否を見るのに使う）
    only_ids  : 採点する q_id の集合（省略すると評価セットの全問。一部だけ実行したときに使う）
    戻り値    : {"metrics": 集計, "by_type": 種類別, "per_question": 1 問ごとの判定}
    """
    by_id = {row["q_id"]: row for row in submission}
    rows = []
    for item in gold["items"]:
        qid = item["q_id"]
        if only_ids is not None and qid not in only_ids:
            continue
        pred = by_id.get(qid, {})
        answer, chunk = pred.get("answer"), pred.get("chunk")
        flags = answer_flags(answer, item["answers"])
        final_set, all_set = set(item["gold_chunks_final"]), set(item["gold_chunks_all"])
        hops = item.get("hops") or []
        # 答えの根拠になる事実ごとの根拠チャンク（比べる問題では 2 つある。事実の情報が無ければ 1 つとして扱う）
        final_hop_sets = [set(hops[i].get("chunks", [])) for i in (item.get("final_hops") or []) if 0 <= i < len(hops)] \
            or [final_set]
        chunk_final = chunk is not None and chunk in final_set
        chunk_any = chunk is not None and chunk in all_set
        row = {
            "q_id": qid, "type": item.get("type"), "answer_kind": item.get("answer_kind"),
            # 答えの根拠が「49」のような短い数字だけの問題は、正解チャンクに無関係なチャンクが混ざりやすいので分けて集計する
            "evidence": "short_numeric" if item.get("short_numeric") else "plain",
            "pred_answer": answer, "pred_chunk": chunk,
            "em": flags["em"], "contains": flags["contains"], "within": flags["within"], "f1": flags["f1"],
            "chunk_final": chunk_final, "chunk_any": chunk_any,
            "missing": qid not in by_id,
            "no_answer": not normalize_answer(answer),
            "abstain": ABSTAIN_MARK in (answer or ""),
            "no_chunk": chunk is None,
        }
        if contexts is not None:
            ctx_list = list(contexts.get(qid, []))
            ctx = set(ctx_list)
            row["ctx_has_final"] = bool(ctx & final_set)                     # 答えの根拠のチャンクが 1 つでも入っている
            row["ctx_ok"] = all(bool(ctx & s) for s in final_hop_sets)       # 答えの根拠になる事実すべての根拠が入っている
            row["ctx_has_all_hops"] = all(bool(ctx & set(h.get("chunks", []))) for h in hops) \
                if hops else row["ctx_has_final"]
            row["ctx_n"] = len(ctx_list)
            # 位置の情報（0 始まり。資料の何番目に答えのチャンクがあり、モデルは何番目を選んだか）
            row["gold_position"] = next((i for i, cid in enumerate(ctx_list) if cid in final_set), None)
            row["pred_position"] = ctx_list.index(chunk) if chunk in ctx_list else None
        # 1 問あたりの点数の候補（本番の採点方法が非公開なので複数の定義を並べて記録する）
        row["score_em_final"] = 0.5 * row["em"] + 0.5 * chunk_final
        row["score_em_any"] = 0.5 * row["em"] + 0.5 * chunk_any
        row["score_contains_final"] = 0.5 * row["contains"] + 0.5 * chunk_final
        row["score_contains_any"] = 0.5 * row["contains"] + 0.5 * chunk_any
        row["score_strict"] = 1.0 * (row["em"] and chunk_final)
        row["score_joint"] = 0.5 * row["em"] + 0.5 * (row["em"] and chunk_final)
        rows.append(row)

    def aggregate(subset):
        keys = ["em", "contains", "within", "f1", "chunk_final", "chunk_any", "missing", "no_answer", "abstain", "no_chunk"]
        names = {"em": "ans_em", "contains": "ans_contains", "within": "ans_within", "f1": "ans_f1"}
        out = {"n": len(subset)}
        for key in keys + list(SCORE_NAMES):
            out[names.get(key, key)] = _mean(float(r[key]) for r in subset)
        for key in SCORE_NAMES:       # 標準誤差は、どの定義の点数についても残す（あとで定義を切り替えられるように）
            out[key + "_stderr"] = _stderr(float(r[key]) for r in subset)
        if subset and "ctx_has_final" in subset[0]:
            out["ctx_has_final"] = _mean(float(r["ctx_has_final"]) for r in subset)
            out["ctx_ok"] = _mean(float(r["ctx_ok"]) for r in subset)
            out["ctx_has_all_hops"] = _mean(float(r["ctx_has_all_hops"]) for r in subset)
            # 検索が成功した問題（答えの根拠が資料にそろっている問題）だけで見た、回答モデル単体の成績
            hit = [r for r in subset if r["ctx_ok"]]
            out["n_ctx_ok"] = len(hit)
            out["ans_em_given_ctx"] = _mean(float(r["em"]) for r in hit)
            out["chunk_final_given_ctx"] = _mean(float(r["chunk_final"]) for r in hit)
        out["pseudo_score"] = out[HEADLINE_METRIC]
        out["pseudo_score_stderr"] = out[HEADLINE_METRIC + "_stderr"]
        return out

    def grouped(field):
        return {name: aggregate([r for r in rows if (r[field] or "?") == name])
                for name in sorted({r[field] or "?" for r in rows})}

    # by_answer_kind: yes_no = はい/いいえ、choice = 比べている 2 つのどちらか、other = それ以外。
    # yes_no と choice は当て推量でも半分ほど当たるので、改善の効果は other と compositional で見る
    return {"metrics": aggregate(rows), "by_type": grouped("type"), "by_answer_kind": grouped("answer_kind"),
            "by_evidence": grouped("evidence"), "per_question": rows}


def recall_at(ranked_ids, gold_item, depths=RECALL_DEPTHS, ordered=True):
    """chunk_id のリストに正解チャンクが入っているかを返す。

    ordered=True : 順位付きのリスト。上位 k 件（k は depths）と、リスト全体（@all）について調べる
    ordered=False: 順位のない集合。リスト全体（@all）だけを調べる
    final = 答えが書かれたチャンクが 1 つでも入っている / all_hops = すべての事実の根拠が入っている
    """
    final_set = set(gold_item["gold_chunks_final"])
    hop_sets = [set(h.get("chunks", [])) for h in gold_item.get("hops", [])] or [final_set]
    out = {}
    if ordered:
        for k in depths:
            top = set(ranked_ids[:k])
            out["final@%d" % k] = bool(top & final_set)
            out["all_hops@%d" % k] = all(bool(top & s) for s in hop_sets)
    whole = set(ranked_ids)
    out["final@all"] = bool(whole & final_set)
    out["all_hops@all"] = all(bool(whole & s) for s in hop_sets)
    return out


def _depth_of(key):
    depth = key.split("@")[1]
    return 10 ** 9 if depth == "all" else int(depth)


def _mean_recall(per_question_recalls, max_len):
    """問題ごとの recall_at の結果を平均する。リストの最大長より深い k は意味が無いので載せない"""
    keys = sorted({k for r in per_question_recalls for k in r}, key=lambda k: (k.split("@")[0], _depth_of(k)))
    out = {}
    for key in keys:
        if key.endswith("@all") or _depth_of(key) <= max_len:
            out[key] = _mean(float(r.get(key, False)) for r in per_question_recalls)
    return out


# =====================================================================
# 3. 評価セットの読み込み
# =====================================================================
def _file_sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def load_gold(eval_dir, eval_set):
    """評価セットの正解を読み込む（疑似評価専用）"""
    path = os.path.join(eval_dir, "sets", eval_set, "gold.json")
    with open(path, encoding="utf-8") as f:
        gold = json.load(f)
    if not isinstance(gold, dict) or not gold.get("items"):
        raise ValueError("評価セットの正解が空である: %s" % path)
    for item in gold["items"]:
        for key in ("q_id", "question", "answers", "gold_chunks_final", "gold_chunks_all"):
            if key not in item:
                raise ValueError("評価セットの項目に %s がない: %s" % (key, item.get("q_id")))
    gold["_sha1"] = _file_sha1(path)
    return gold


# =====================================================================
# 4. 記録
# =====================================================================
JST = datetime.timezone(datetime.timedelta(hours=9))


def _now():
    return datetime.datetime.now(JST)


def _stamp(dt=None):
    return (dt or _now()).strftime("%Y%m%d-%H%M%S")


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _jsonable(value, depth=0):
    """設定値を JSON に書ける形へ（単純な型だけ残し、それ以外は型名にする）"""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth > 6:
        return "<%s>" % type(value).__name__
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, depth + 1) for v in list(value)[:200]]
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in list(value.items())[:200]}
    return "<%s>" % type(value).__name__


# 記録に残す設定の名前。質問や検索結果を持つ変数（TARGET_QUESTIONS・DENSE_RESULTS など）は絶対に入れない。
CONFIG_NAMES = (
    "RUN_ID", "MODE", "NOTEBOOK_NAME", "GENCONFIG_SHA256", "EVAL_SET",
    "RETRIEVERS", "BM25_INDEX", "EMB_INDICES", "EMBED_CONFIGS", "EMBED_BATCH_SIZE",
    "DENSE_QUERY_BATCH_SIZE", "RERANKER_CONFIGS", "USE_RERANKER", "RERANKER_NAME", "DEVICE", "FUSION", "BM25_K1", "BM25_B",
    "RETRIEVER_TOP_K", "RRF_K", "FUSED_TOP_K", "RERANK_CANDIDATES", "CONTEXT_TOP_K", "HF_REPO", "HF_REVISION",
    "QUESTION_LIMIT", "GENERATOR", "SEED", "GEN_BATCH_SIZE",
)


def _simple_value(value):
    """run 固有の設定（EXTRA_CONFIG_NAMES）として記録してよい値か。数値・真偽値・短い文字列と、その短いリストだけを認める。
    辞書は認めない（質問文をキーにした辞書などが紛れ込むのを防ぐ）"""
    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, str):
        return len(value) <= 200
    if isinstance(value, (list, tuple)):
        return len(value) <= 50 and all(v is None or isinstance(v, (bool, int, float)) or
                                        (isinstance(v, str) and len(v) <= 200) for v in value)
    return False


def _collect_config(g):
    config = {}
    for name in CONFIG_NAMES:
        if name in g:
            config[name] = _jsonable(g[name])
    for name in g.get("EXTRA_CONFIG_NAMES", []):
        if isinstance(name, str) and name in g and name not in config:
            config[name] = _jsonable(g[name]) if _simple_value(g[name]) else "<記録しない型: %s>" % type(g[name]).__name__
    return config


def _prompt_template(g):
    """プロンプトの文面を、質問や資料の中身を入れずに記録する（ダミーの印を入れて組み立てる）"""
    out = {}
    fn = g.get("answer_prompt")
    if fn is None:
        return out
    try:
        out["rendered_with_placeholders"] = fn("〈質問〉", [{"chunk_id": 0, "title": "〈タイトル〉", "text": "〈本文〉"}])
    except Exception as e:   # プロンプト関数の都合で失敗しても記録は続ける
        out["render_error"] = "%s: %s" % (type(e).__name__, e)
    try:
        out["source"] = inspect.getsource(fn)
    except Exception:
        pass
    text = out.get("source") or out.get("rendered_with_placeholders") or ""
    out["sha1"] = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return out


def _log(message):
    print("[harness] " + message)


def _note_error(label, err):
    """診断や補助の処理が失敗したことを、記録用に控える（疑似評価のときだけ使う）。
    KeyError の文言はキーそのもの（質問文のことがある）なので、型の名前だけを残す"""
    message = "" if isinstance(err, (KeyError, IndexError)) else str(err)[:300]
    _STATE.setdefault("errors", []).append("%s %s: %s" % (label, type(err).__name__, message))


def _cell_label(raw_cell):
    for line in (raw_cell or "").splitlines():
        line = line.strip()
        if line:
            return line[:80]
    return ""


def _append_cell_log(entry):
    path = _STATE.get("cell_log_path")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def log_event(name):
    """セルのログに、区切りの印を 1 行書く。ログの最後がこの印（"release" や "harness_detached"）なら、正常に終わっている
    （印が無く、開始の行だけで終わっているセルは、カーネルごと落ちたセル）"""
    _append_cell_log({"event": str(name), "time": _now().isoformat(timespec="seconds")})


def _memory_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round(vm.available / 2 ** 30, 1), round(vm.total / 2 ** 30, 1)
    except Exception:
        return None, None


def _unregister_cell_hooks():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is None:
            return
        for name, fn in getattr(ip, "_rag_harness_hooks", []):
            try:
                ip.events.unregister(name, fn)
            except Exception:
                pass
        ip._rag_harness_hooks = []
    except Exception:
        pass


def _release_runtime():
    """エラーで止まったとき用。記録を Drive に書き終えてからランタイムを解放する。書き終えたか確かめられなければ解放しない"""
    try:
        from google.colab import drive, runtime
    except Exception:
        return
    print("[harness] エラーで止まったので、Drive への書き込みを終えてからランタイムを解放する（原因は eval/records/logs/ に残る）")
    try:
        drive.flush_and_unmount(timeout_ms=600000)
    except Exception as e:
        print("[harness] Drive への書き込みを確認できなかったので、ランタイムは解放しない: %s" % e)
        return
    runtime.unassign()


def _register_cell_hooks(g):
    """セルごとの開始・終了・所要時間・成否を記録する（出力の中身は記録しない）。失敗しても実行は止めない"""
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is None:
            return
        _unregister_cell_hooks()      # 同じセッションでやり直したとき（モジュールを読み直したときも含む）に二重登録しない
        submit = _STATE.get("mode") == "submit"

        def pre_run_cell(info):
            try:
                _STATE["cell_t0"] = time.time()
                available, _ = _memory_gb()
                # 開始の行だけあって終了の行が無いセルは、カーネルごと落ちたセル（メモリ不足など）と分かる
                _append_cell_log({"event": "start", "time": _now().isoformat(timespec="seconds"),
                                  "cell": _cell_label(getattr(info, "raw_cell", "")), "ram_available_gb": available})
            except Exception:
                pass

        def post_run_cell(result):
            try:
                t0 = _STATE.get("cell_t0") or time.time()
                err = getattr(result, "error_before_exec", None) or getattr(result, "error_in_exec", None)
                info = getattr(result, "info", None)
                entry = {
                    "event": "end",
                    "time": _now().isoformat(timespec="seconds"),
                    "cell": _cell_label(getattr(info, "raw_cell", "")),
                    "elapsed_s": round(time.time() - t0, 1),
                    "ok": err is None,
                }
                if err is not None:
                    entry["error_type"] = type(err).__name__
                    tb = traceback.extract_tb(getattr(err, "__traceback__", None))
                    entry["where"] = ["%s:%s in %s" % (os.path.basename(fr.filename), fr.lineno, fr.name) for fr in tb[-6:]]
                    if not submit and not isinstance(err, (KeyError, IndexError)):
                        # エラーの文言を残すのは疑似評価のときだけ。本番では、型と発生箇所だけを残す
                        # （文言に質問文や検索結果が紛れ込む余地をなくす）。KeyError の文言はキーそのもの
                        # （質問文のことがある）なので、疑似評価でも残さない
                        entry["error"] = str(err)[:500]
                _STATE.setdefault("cells", []).append(entry)
                _append_cell_log(entry)
                # エラーで止まったときの解放は、疑似評価の実行中に、ユーザーが実行したセルがエラーになったときだけ
                if (err is not None and not submit and not isinstance(err, KeyboardInterrupt)
                        and _STATE.get("release_on_error") and getattr(info, "store_history", True)):
                    _release_runtime()
            except Exception:
                pass

        ip.events.register("pre_run_cell", pre_run_cell)
        ip.events.register("post_run_cell", post_run_cell)
        ip._rag_harness_hooks = [("pre_run_cell", pre_run_cell), ("post_run_cell", post_run_cell)]
    except Exception as e:
        _log("セルの記録を開始できなかった（実行は続ける）: %s" % e)


def _timing():
    """所要時間（分）。自動再起動の前（1 回目: インストールまで）と後（2 回目）を分けて数える。
    時刻は [追加: setup-restart] のセルが目印ファイルに書いたものを使う。目印が無ければ分からないので None にする
    （None を 180 分以内とはみなさない）"""
    now = time.time()
    out = {"from_config_min": round((now - _STATE.get("t_start", now)) / 60, 1),
           "first_pass_min": None, "second_pass_min": None, "active_min": None}
    setup = _STATE.get("setup") or {}
    first, killed, second = setup.get("first_pass_start"), setup.get("killed_at"), setup.get("second_pass_start")
    if first and killed and killed >= first:
        out["first_pass_min"] = round((killed - first) / 60, 1)
    if second and now >= second:
        out["second_pass_min"] = round((now - second) / 60, 1)
    if out["first_pass_min"] is not None and out["second_pass_min"] is not None:
        # 実行していた時間の合計（再起動してから [すべてのセルを実行] を押し直すまでの待ち時間は含まない）
        out["active_min"] = round(out["first_pass_min"] + out["second_pass_min"], 1)
    return out


def _read_setup_mark():
    try:
        with open(SETUP_MARK, encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _package_versions():
    """実行環境の補足（カーネルまわりのライブラリの版）。import はせず、インストール情報だけを読む"""
    import importlib.metadata as md
    out = {}
    for name in ("jupyter_client", "ipykernel", "ipython", "numpy", "huggingface_hub", "tokenizers", "google-colab"):
        try:
            out[name] = md.version(name)
        except Exception:
            out[name] = None
    return out


def _base_record(g, kind):
    _, ram_total = _memory_gb()
    return {
        "record_version": 3,
        "pseudo_eval_version": VERSION,
        "kind": kind,                       # "eval" | "eval_retrieval" | "submit"
        "run_id": g.get("RUN_ID"),
        "notebook": g.get("NOTEBOOK_NAME"),
        "mode": g.get("MODE"),
        "eval_set": g.get("EVAL_SET") if kind != "submit" else None,
        "packages": _package_versions(),
        "started_at": _STATE.get("started_at"),
        "finished_at": _now().isoformat(timespec="seconds"),
        "timing": _timing(),
        "retrieval_min": round((_STATE["t_retrieval"] - _STATE["t_start"]) / 60, 1) if _STATE.get("t_retrieval") else None,
        "ram_total_gb": ram_total,
        "env": _jsonable(g.get("ENV")),
        "config": _collect_config(g),
        "cells": [c for c in _STATE.get("cells", [])],
    }


def _record_path(g, kind):
    target = "official" if kind == "submit" else g.get("EVAL_SET")
    name = "%s__%s__%s__%s.json" % (g.get("RUN_ID"), kind.replace("_", ""), target, _STATE["stamp"])
    return os.path.join(g["EVAL_DIR"], "records", name)


# =====================================================================
# 5. run ノートブックから呼ぶ入口
# =====================================================================
_FROZEN_NAMES = ("MODE", "RUN_ID", "WORK_DIR", "RUN_DIR", "QUESTIONS_PATH")


def _check_unchanged(g):
    """start_run のあとで実行モードや作業フォルダが変わっていないかを確かめる（セルを部分的に実行し直したときの事故を防ぐ）"""
    if not _STATE.get("mode"):
        raise RuntimeError("start_run が呼ばれていない（harness-start のセルを先に実行すること）")
    frozen = _STATE.get("frozen", {})
    changed = [name for name in _FROZEN_NAMES if g.get(name) != frozen.get(name)]
    if changed:
        raise RuntimeError("記録を始めたあとで設定が変わっている（%s）。セッションを再起動して、最初から実行し直すこと"
                           % "・".join(changed))


def start_run(g, kind):
    """[step1.1 config] の直後に呼ぶ。kind はノートブックの種類（"eval" = 疑似評価用 / "submit" = 本番用）"""
    if kind not in ("eval", "submit"):
        raise ValueError('kind は "eval" か "submit" にすること: %r' % (kind,))
    mode = g.get("MODE")
    if mode != kind:
        raise ValueError("このノートブックは %s 用なので、MODE は %r のまま使うこと（いまの MODE: %r）。"
                         "本番は *_submit.ipynb、疑似評価は _submit の付かないノートブックを使う" % (kind, kind, mode))
    for name in ("RUN_ID", "EVAL_DIR", "BASE_WORK_DIR", "WORK_DIR", "QUESTIONS_PATH", "RUN_DIR"):
        if name not in g:
            raise NameError("設定セルに %s がない（[step1.1 config] を先に実行すること）" % name)
    if not os.path.isdir(g["EVAL_DIR"]):
        raise FileNotFoundError("疑似評価システムのフォルダがない: %s（Drive がマウントされているか確認すること）" % g["EVAL_DIR"])
    if any(name in g for name in ("generator", "generation_inputs")):
        raise RuntimeError("このセッションでは、すでに検索か回答生成が動いている。[ランタイム] → [セッションを再起動する] のあと、"
                           "[すべてのセルを実行] でやり直すこと")
    sets_root = os.path.normpath(os.path.join(g["EVAL_DIR"], "sets"))
    official_questions = os.path.normpath(os.path.join(g["BASE_WORK_DIR"], "questions.json"))
    if kind == "eval":
        if not os.path.normpath(g["WORK_DIR"]).startswith(sets_root + os.sep):
            raise ValueError("疑似評価なのに作業フォルダが評価セットの下でない: %s" % g["WORK_DIR"])
    else:
        if os.path.normpath(g["QUESTIONS_PATH"]) != official_questions:
            raise ValueError("本番なのに質問ファイルの場所が配布どおりでない: %s" % g["QUESTIONS_PATH"])
        if g.get("QUESTION_LIMIT") is not None:
            raise ValueError("本番では QUESTION_LIMIT を None にすること（一部の質問だけの提出ファイルを作らないため）")

    _STATE.clear()
    _STATE.update({
        "mode": kind, "t_start": time.time(), "started_at": _now().isoformat(timespec="seconds"), "stamp": _stamp(),
        "cells": [], "errors": [], "frozen": {name: g.get(name) for name in _FROZEN_NAMES},
        "setup": _read_setup_mark(),
        # エラーで止まったときの解放は、疑似評価で、かつ「最後まで終わったら解放する」設定のときだけ
        "release_on_error": kind == "eval" and bool(g.get("RELEASE_RUNTIME_ON_ERROR"))
                            and bool(g.get("RELEASE_RUNTIME_AT_END", True)),
    })
    logs_dir = os.path.join(g["EVAL_DIR"], "records", "logs")
    os.makedirs(logs_dir, exist_ok=True)
    _STATE["cell_log_path"] = os.path.join(logs_dir, "%s__%s__%s.jsonl" % (g["RUN_ID"], kind, _STATE["stamp"]))

    if kind == "eval":
        selftest()
        eval_set = g.get("EVAL_SET")
        if not os.path.isfile(os.path.join(g["EVAL_DIR"], "sets", str(eval_set), "gold.json")) \
                or not os.path.isfile(g["QUESTIONS_PATH"]):
            raise FileNotFoundError("評価セット %s がない。先に eval/eval00_build_evalsets.ipynb を実行すること" % eval_set)
        gold = load_gold(g["EVAL_DIR"], eval_set)
        with open(g["QUESTIONS_PATH"], encoding="utf-8") as f:
            set_questions = json.load(f)
        if [q["q_id"] for q in set_questions] != [item["q_id"] for item in gold["items"]]:
            raise ValueError("評価セットの questions.json と gold.json の q_id が一致しない: %s" % eval_set)
        _STATE["gold"] = gold
        _STATE["gold_by_id"] = {item["q_id"]: item for item in gold["items"]}
        _log("疑似評価 / RUN_ID=%s / 評価セット %s（%d 問、作成 %s）"
             % (g["RUN_ID"], eval_set, len(gold["items"]), gold.get("meta", {}).get("built_at")))
        if g.get("QUESTION_LIMIT") is not None:
            _log("[注意] QUESTION_LIMIT = %r なので、一部の問題だけを実行する（記録には「一部」と残り、スコア表には載らない）"
                 % (g["QUESTION_LIMIT"],))
        _log("出力先: %s（評価セットの回答。提出しない）" % g["RUN_DIR"])
    else:
        _archive_previous_outputs(g)
        _log("本番 / RUN_ID=%s（評価データは読み込まない）" % g["RUN_ID"])
        _log("提出ファイルの出力先: %s/submission.json（編集せずにそのまま提出する）" % g["RUN_DIR"])
    _register_cell_hooks(g)
    _append_cell_log({"event": "harness_start", "time": _STATE["started_at"], "run_id": g["RUN_ID"], "mode": kind,
                      "pseudo_eval_version": VERSION})
    return _STATE


def report_start_failure(g, kind, err):
    """start_run が途中で止まったときに、原因を記録に残す（疑似評価用のノートブックの harness-start から呼ぶ）"""
    try:
        logs_dir = os.path.join(g["EVAL_DIR"], "records", "logs")
        os.makedirs(logs_dir, exist_ok=True)
        entry = {"event": "start_failed", "time": _now().isoformat(timespec="seconds"), "run_id": g.get("RUN_ID"),
                 "mode": kind, "error_type": type(err).__name__, "pseudo_eval_version": VERSION}
        frames = traceback.extract_tb(getattr(err, "__traceback__", None))
        entry["where"] = ["%s:%s in %s" % (os.path.basename(fr.filename), fr.lineno, fr.name) for fr in frames[-6:]]
        if kind == "eval" and not isinstance(err, (KeyError, IndexError)):
            entry["error"] = str(err)[:500]
        path = os.path.join(logs_dir, "%s__%s__%s.jsonl" % (g.get("RUN_ID"), kind, _stamp()))
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _executed_cell_sha256(first_line_prefix):
    """このセッションで実行したセルのうち、1 行目が指定の文字列で始まる最後のもののハッシュ（前後の空白は除いて計算する）。
    ノートブックの生成時に控えた値（GENCONFIG_SHA256）と比べて、プロンプトや生成設定が書き換えられていないかを確かめる"""
    try:
        from IPython import get_ipython
        history = get_ipython().user_ns.get("In") or []
        for source in reversed(list(history)):
            if isinstance(source, str) and source.lstrip().startswith(first_line_prefix):
                return hashlib.sha256(source.strip().encode("utf-8")).hexdigest()
    except Exception:
        pass
    return None


def _archive_previous_outputs(g):
    """本番で、同じ RUN_ID の出力がすでにあるときは、上書きされないように prev-<日時>/ へ移す（中身には手を加えない）"""
    run_dir = g["RUN_DIR"]
    names = [n for n in ("submission.json", "retrieval_config.json", "generation_config.json")
             if os.path.isfile(os.path.join(run_dir, n))]
    if "submission.json" not in names:
        return
    dest = os.path.join(run_dir, "prev-%s" % _STATE["stamp"])
    os.makedirs(dest, exist_ok=True)
    for name in names:
        shutil.move(os.path.join(run_dir, name), os.path.join(dest, name))
    _log("[注意] 同じ RUN_ID の出力がすでにあったので、%s へ移した（提出済みのファイルを上書きしないため）" % dest)


def _stage_lists(g, question):
    """検索の各段階の chunk_id の並びを取り出す（診断用）。戻り値は {段階名: (chunk_id のリスト, 順位付きか)}"""
    stages = {}
    results = {}
    for name in g.get("RETRIEVERS", []):
        try:
            results[name] = g["SEARCHERS"][name](question)
            stages["retriever:" + name] = ([cid for cid, _ in results[name]], True)
        except Exception as e:
            _note_error("retriever:" + str(name), e)
    if results:
        try:
            stages["fused"] = (list(g["fuse"](results)), True)
        except Exception as e:
            _note_error("fuse", e)
    trace = (g.get("RETRIEVE_TRACE") or {}).get(question)
    if isinstance(trace, dict):
        for name, ids in trace.items():
            if isinstance(ids, (list, tuple)):
                # 名前が "set:" で始まるものは、順位のない集合（リスト全体に正解があるかだけを見る）
                stages["trace:" + str(name)] = ([int(c) for c in ids], not str(name).startswith("set:"))
    return stages


def _compare_rerankers(g, inputs, gold_by_id):
    """統合結果の上位（リランクにかける候補）を、使えるリランカーそれぞれで並べ替えたときの再現率を比べる。
    設定セルで EVAL_COMPARE_RERANKERS = True にした疑似評価だけで行う（数分かかる）"""
    configs = g.get("RERANKER_CONFIGS") or {}
    n_candidates = g.get("RERANK_CANDIDATES", 50)
    candidates = {}
    for item in inputs:
        results = {name: g["SEARCHERS"][name](item["question"]) for name in g["RETRIEVERS"]}
        candidates[item["q_id"]] = g["get_chunks"](list(g["fuse"](results))[:n_candidates])
    scores = {}
    for name, spec in configs.items():
        t0 = time.time()
        shared = bool(g.get("USE_RERANKER")) and g.get("RERANKER_NAME") == name and g.get("reranker") is not None
        model = g["reranker"] if shared else g["Reranker"](spec)
        try:
            scores[name] = {}
            for item in inputs:
                chunks = candidates[item["q_id"]]
                scores[name][item["q_id"]] = model.score(
                    item["question"], [c["title"] + "\n" + c["text"] for c in chunks]) if chunks else []
        finally:
            if not shared:
                del model
                g["free_gpu"]()
        _log("リランカー %s で採点した（%.0f s）" % (name, time.time() - t0))

    def zscores(values):
        if not values:
            return []
        mu = sum(values) / len(values)
        sd = math.sqrt(sum((v - mu) ** 2 for v in values) / len(values)) or 1.0
        return [(v - mu) / sd for v in values]

    names = sorted(scores)
    combos = [(n,) for n in names] + [tuple(c) for c in (names[i:j] for i in range(len(names))
                                                         for j in range(i + 2, len(names) + 1))]
    if len(names) == 3 and (names[0], names[2]) not in combos:
        combos.append((names[0], names[2]))
    out = {}
    for combo in combos:
        rows = []
        for item in inputs:
            chunks = candidates[item["q_id"]]
            gold_item = gold_by_id.get(item["q_id"])
            if gold_item is None:
                continue
            total = [0.0] * len(chunks)
            for name in combo:
                # リランカーごとに点数の幅が違うので、問題ごとに標準化してから足す
                for i, z in enumerate(zscores(scores[name][item["q_id"]])):
                    total[i] += z
            order = sorted(range(len(chunks)), key=lambda i: (-total[i], chunks[i]["chunk_id"]))
            rows.append(recall_at([chunks[i]["chunk_id"] for i in order], gold_item))
        out["rerank:" + "+".join(combo)] = _mean_recall(rows, n_candidates)
    return out


def after_retrieval(g):
    """[step6.2 validate] の直後に呼ぶ。
    疑似評価: 検索の各段階で正解チャンクを拾えているかを調べる / 本番: 実行記録を保存し、セルの記録を止める"""
    if _STATE.get("mode") == "submit":
        return _after_retrieval_submit(g)       # 本番は、確認も含めて「必ず記録の仕組みを外す」処理の中で行う
    _check_unchanged(g)
    _STATE["t_retrieval"] = time.time()
    inputs = g["generation_inputs"]

    gold_by_id = _STATE["gold_by_id"]
    unknown = [item["q_id"] for item in inputs if item["q_id"] not in gold_by_id]
    if unknown:
        raise RuntimeError("評価セットに無い q_id が %d 件ある。評価セット以外の質問を読み込んでいるので、ここで止める" % len(unknown))
    main_k = g["CONTEXT_TOP_K"]
    wide_k = max(main_k, WIDE_K)
    _STATE["partial"] = len(inputs) < len(gold_by_id)

    # 1) 上位 wide_k 件まで取り直す（生成設定の比較と、深さごとの再現率に使う）
    wide, consistent = {}, 0
    t0 = time.time()
    try:
        g["CONTEXT_TOP_K"] = wide_k
        for item in inputs:
            wide[item["q_id"]] = g["retrieve"](item["question"])
    finally:
        g["CONTEXT_TOP_K"] = main_k
    for item in inputs:
        main_ids = [c["chunk_id"] for c in item["contexts"]]
        if [c["chunk_id"] for c in wide[item["q_id"]][:len(main_ids)]] == main_ids:
            consistent += 1
    _STATE["wide"] = wide
    _STATE["main_contexts"] = {item["q_id"]: [c["chunk_id"] for c in item["contexts"]] for item in inputs}
    _STATE["wide_prefix_consistent"] = consistent / max(len(inputs), 1)
    _log("上位 %d 件まで取り直した（%.0f s）。この run の資料と同じ並びの先頭になっている問題: %d / %d"
         % (wide_k, time.time() - t0, consistent, len(inputs)))

    # 2) 段階ごとの再現率
    per_stage, max_len = collections.defaultdict(list), collections.defaultdict(int)
    for item in inputs:
        gold_item = gold_by_id[item["q_id"]]
        ranking = [c["chunk_id"] for c in wide[item["q_id"]]]
        per_stage["final_ranking"].append(recall_at(ranking, gold_item))
        max_len["final_ranking"] = max(max_len["final_ranking"], len(ranking))
        for name, (ids, ordered) in _stage_lists(g, item["question"]).items():
            per_stage[name].append(recall_at(ids, gold_item, ordered=ordered))
            max_len[name] = max(max_len[name], len(ids))
    diagnostics = {name: dict(_mean_recall(rows, max_len[name]), max_len=max_len[name]) for name, rows in per_stage.items()}

    # 3) リランカーの比較（指定されたときだけ）
    if g.get("EVAL_COMPARE_RERANKERS"):
        try:
            for name, values in _compare_rerankers(g, inputs, gold_by_id).items():
                diagnostics[name] = dict(values, max_len=g.get("RERANK_CANDIDATES", 50))
        except Exception as e:
            _note_error("compare_rerankers", e)
            _log("リランカーの比較は失敗した（ほかの診断と採点は続ける）: %s" % type(e).__name__)
    _STATE["retrieval_diagnostics"] = diagnostics

    _log("正解チャンクの再現率（final = 答えが書かれたチャンク / all_hops = 根拠をすべて。@all = その段階の候補全体）")
    for name in sorted(diagnostics):
        d = diagnostics[name]
        shown = "  ".join("%s=%.2f" % (k.split("@")[1], d[k]) for k in d
                          if k.startswith("final@") and k.split("@")[1] in ("1", "2", "5", "10", "50", "all"))
        shown2 = "  ".join("%s=%.2f" % (k.split("@")[1], d[k]) for k in d
                           if k.startswith("all_hops@") and k.split("@")[1] in ("5", "10", "50", "all"))
        print("    %-26s final: %s | all_hops: %s" % (name, shown, shown2))

    # 4) 後から採点し直せるように、検索結果の chunk_id だけを保存する
    try:
        _write_json(os.path.join(g["RUN_DIR"], "eval_contexts.json"),
                    {"gold_sha1": _STATE["gold"].get("_sha1"), "main_k": main_k, "wide_k": wide_k,
                     "main": _STATE["main_contexts"],
                     "wide": {qid: [c["chunk_id"] for c in ctxs] for qid, ctxs in wide.items()}})
    except Exception as e:
        _note_error("eval_contexts", e)

    # 5) 検索の診断だけの記録を、ここで保存しておく（このあとの回答生成で止まっても、診断は残る）
    try:
        record = _base_record(g, "eval_retrieval")
        record.update({"gold_sha1": _STATE["gold"].get("_sha1"), "partial": _STATE["partial"],
                       "n_gold": len(gold_by_id), "n_scored": len(inputs),
                       "retrieval_diagnostics": diagnostics,
                       "wide_prefix_consistent": _STATE["wide_prefix_consistent"],
                       "harness_errors": list(_STATE.get("errors", []))})
        _write_json(_record_path(g, "eval_retrieval"), record)
    except Exception as e:
        _note_error("eval_retrieval record", e)
    return diagnostics


def _after_retrieval_submit(g):
    """本番: 実行記録を保存して、セルの記録を止める。このあとの推論セルは配布コードだけで動く"""
    record = None
    try:
        _check_unchanged(g)
        _STATE["t_retrieval"] = time.time()
        inputs = g["generation_inputs"]
        questions = g.get("questions") or []
        if [item["q_id"] for item in inputs] != [q["q_id"] for q in questions]:
            raise RuntimeError("検索結果の件数・並びが、読み込んだ質問と一致しない（%d 件 / %d 件）。全問を対象に実行し直すこと"
                               % (len(inputs), len(questions)))
        try:
            record = _base_record(g, "submit")
            record.update({
                "stage": "retrieval_done",      # 記録するのは検索が終わった時点まで。回答生成の終了時刻は提出ファイルの更新時刻で分かる
                "n_questions": len(inputs),
                "submission_path": os.path.join(g["RUN_DIR"], "submission.json"),
                "official_score": NOT_YET,      # Omnicampus に提出してスコアが示されるまで「未入手」のままにする
            })
            out = _record_path(g, "submit")
            _write_json(out, record)
            _log("本番の実行記録を保存した: %s" % out)
            timing = record["timing"]
            if timing["active_min"] is not None:
                _log("ここまでの所要時間: 設定セルから %.1f 分（インストールを含めた合計 %.1f 分。上限は全体で 180 分）"
                     % (timing["from_config_min"], timing["active_min"]))
            else:
                _log("ここまでの所要時間: 設定セルから %.1f 分（インストールの時間は含まない。上限は全体で 180 分）"
                     % timing["from_config_min"])
        except Exception as e:
            # 記録を残せなくても、提出ファイルの作成は止めない（記録は補助で、推論には関係しない）
            _log("本番の実行記録は保存できなかった（%s）。このまま先へ進んでよい" % type(e).__name__)
    finally:
        # 成否にかかわらず、ここで記録の仕組みを外す。このあとの推論セルは配布コードだけで動く
        log_event("harness_detached")       # ログの最後がこの印なら、検索までは正常に終わっている
        _unregister_cell_hooks()
        _detach_from_notebook(g)
    _log("このあとは配布コードのままの推論セルだけが動く。終わったら %s/submission.json を、編集せずに Omnicampus へ提出する"
         % g["RUN_DIR"])
    return record


def _detach_from_notebook(g):
    """harness-start のセルが変えた設定（モジュールの検索パスなど）を元に戻す"""
    try:
        import sys
        eval_dir = g.get("EVAL_DIR")
        while eval_dir in sys.path:
            sys.path.remove(eval_dir)
        sys.dont_write_bytecode = bool(g.get("_HARNESS_PREV_DONT_WRITE_BYTECODE", False))
    except Exception:
        pass


# ---------------------------------------------------------------------
# 生成設定の比較（疑似評価のときだけ）。プロンプトは固定の指示文だけで、例は入れない
# ---------------------------------------------------------------------
def _contexts_block(contexts):
    return "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)


def prompt_extract(question, contexts):
    """p2: 抜き出しを明示し、「特定できません」の逃げ道をなくす"""
    return (
        "あなたは、資料から答えを抜き出す質問応答システムです。\n"
        "資料は「[chunk_id=番号] 記事タイトル」の行と、その記事の本文の一部からなります。\n"
        "次の規則に従って質問に答えてください。\n"
        "- 答えは資料に書かれている語句を使い、できるだけ短く書く（人名・地名・作品名・日付・数値などの語句だけ。文や説明にしない）。\n"
        "- 質問が複数の段階を踏む場合（ある資料で人物や作品を特定し、別の資料でその情報を調べる場合など）は、"
        "資料をたどって、最後に求められているものだけを答える。\n"
        "- chunk_id には、最終的な答えが書かれている資料の chunk_id を1つ選ぶ。\n"
        "- 必ず資料の中から最も適切な答えを選ぶ。\n"
        '出力は JSON だけにする。形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + _contexts_block(contexts) + "\n\n質問: " + question
    )


def prompt_question_first(question, contexts):
    """p3: p2 と同じ規則で、質問を資料の前後に置く（長い資料のあとでも質問を見失わないように）"""
    return (
        "あなたは、資料から答えを抜き出す質問応答システムです。\n"
        "質問: " + question + "\n\n"
        "次の資料を読んで、上の質問に答えてください。資料は「[chunk_id=番号] 記事タイトル」の行と、その記事の本文の一部からなります。\n\n"
        "資料:\n" + _contexts_block(contexts) + "\n\n"
        "規則:\n"
        "- 答えは資料に書かれている語句を使い、できるだけ短く書く（人名・地名・作品名・日付・数値などの語句だけ。文や説明にしない）。\n"
        "- 質問が複数の段階を踏む場合は、資料をたどって、最後に求められているものだけを答える。\n"
        "- chunk_id には、最終的な答えが書かれている資料の chunk_id を1つ選ぶ。\n"
        "- 必ず資料の中から最も適切な答えを選ぶ。\n"
        '出力は JSON だけにする。形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "質問（再掲）: " + question
    )


def prompt_minimal(question, contexts):
    """p4: 指示を最小限にしたもの"""
    return (
        "資料を読んで質問に答えてください。answer は資料中の短い語句、chunk_id はその答えが書かれている資料の番号です。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + _contexts_block(contexts) + "\n\n質問: " + question
    )


PROMPTS = {"p2_extract": prompt_extract, "p3_question_first": prompt_question_first, "p4_minimal": prompt_minimal}

# 既定の比較。"prompt": "run" は run ノートブックの answer_prompt。資料の選び方は次のどれかで指定する。
#   "k"   : 取り直した検索結果の先頭 k 件（None は run の CONTEXT_TOP_K）
#   "take": 取り直した検索結果の中の位置を、渡す順に並べたリスト（0 始まり）
#   "pick": run ノートブックが用意した関数 EVAL_VARIANT_CONTEXTS(質問文, 比較の指定) に任せる（検索の段階を指定したいとき）
DEFAULT_GEN_VARIANTS = [
    {"name": "run_again", "prompt": "run", "k": None},              # この run と同じ設定をもう一度（再現性の確認）
    {"name": "run_k3", "prompt": "run", "k": 3},
    {"name": "run_k10", "prompt": "run", "k": 10},
    {"name": "p2", "prompt": "p2_extract", "k": None},
    {"name": "p2_k3", "prompt": "p2_extract", "k": 3},
    {"name": "p2_k10", "prompt": "p2_extract", "k": 10},
    {"name": "p3", "prompt": "p3_question_first", "k": None},
    {"name": "p3_k3", "prompt": "p3_question_first", "k": 3},
    {"name": "p4", "prompt": "p4_minimal", "k": None},
    {"name": "p2_reversed", "prompt": "p2_extract", "k": None, "order": "reversed"},   # 最上位の資料を質問の直前に置く
    {"name": "run_greedy", "prompt": "run", "k": None, "sampling": {"temperature": 0.0}},
]


def _generate(g, prompts, schemas, sampling_overrides):
    """run ノートブックの VLLMGenerator と同じ呼び方で生成する。サンプリング設定だけ上書きできる"""
    generator = g["generator"]
    sampling = dict(generator.sampling)
    sampling.update(sampling_overrides or {})
    use_schema = generator.spec["use_structured_outputs"]
    step = int(g.get("GEN_BATCH_SIZE") or 10)       # この run の回答生成と同じ件数ずつまとめる
    outputs = []
    for start in range(0, len(prompts), step):
        params = [generator.SamplingParams(
            **sampling, structured_outputs=generator.StructuredOutputsParams(json=s) if use_schema else None)
            for s in schemas[start:start + step]]
        conversations = [[{"role": "user", "content": p}] for p in prompts[start:start + step]]
        outs = generator.llm.chat(conversations, params, use_tqdm=False,
                                  chat_template_kwargs={"enable_thinking": generator.spec["enable_thinking"]})
        outputs.extend(o.outputs[0].text for o in outs)
    return outputs


def _variant_positions(variant, main_k, wide_len):
    if variant.get("take") is not None:
        positions = [int(p) for p in variant["take"] if 0 <= int(p) < wide_len]
    else:
        positions = list(range(min(variant.get("k") or main_k, wide_len)))
    if variant.get("order") == "reversed":
        positions.reverse()
    return positions


def _variant_contexts(g, variant, item, main_k):
    """比較 1 通りについて、1 問ぶんの資料（生成モデルに渡す順）を作る"""
    if variant.get("pick") is not None:
        fn = g.get("EVAL_VARIANT_CONTEXTS")
        if fn is None:
            raise ValueError("この run には、検索の段階を指定する比較（pick）の用意が無い")
        contexts = [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}
                    for c in fn(item["question"], variant)]
        if variant.get("order") == "reversed":
            contexts.reverse()
        return contexts
    ranked = _STATE["wide"][item["q_id"]]
    return [ranked[p] for p in _variant_positions(variant, main_k, len(ranked))]


def _run_variant(g, variant):
    main_k = g["CONTEXT_TOP_K"]
    prompt_fn = g["answer_prompt"] if variant.get("prompt", "run") == "run" else PROMPTS[variant["prompt"]]
    items = [{"q_id": item["q_id"], "question": item["question"], "contexts": _variant_contexts(g, variant, item, main_k)}
             for item in g["generation_inputs"]]
    prompts = [prompt_fn(it["question"], it["contexts"]) for it in items]
    schemas = [g["answer_schema"](it["contexts"]) for it in items]
    t0 = time.time()
    raws = _generate(g, prompts, schemas, variant.get("sampling"))
    submission = []
    for it, raw in zip(items, raws):
        answer, cid = g["parse_answer"](raw)
        submission.append({"q_id": it["q_id"], "answer": answer, "chunk": cid})
    scored = score_submission(submission, _STATE["gold"],
                              contexts={it["q_id"]: [c["chunk_id"] for c in it["contexts"]] for it in items},
                              only_ids={it["q_id"] for it in items})
    counts = [len(it["contexts"]) for it in items]
    mean_count = _mean(counts)
    return {"name": variant["name"], "spec": _jsonable(variant),
            # 位置で指定した比較では、使った位置。段階で指定した比較（pick）では None
            "positions": None if variant.get("pick") is not None
            else _variant_positions(variant, main_k, max(WIDE_K, main_k)),
            "k": int(mean_count) if counts and min(counts) == max(counts) else round(mean_count, 1),
            "n_contexts_min": min(counts) if counts else 0, "n_contexts_max": max(counts) if counts else 0,
            "seconds": round(time.time() - t0, 1), "metrics": scored["metrics"], "by_type": scored["by_type"],
            "by_answer_kind": scored["by_answer_kind"], "by_evidence": scored["by_evidence"],
            "_per_question": {row["q_id"]: row[HEADLINE_METRIC] for row in scored["per_question"]}}


def _paired(base, other):
    """同じ問題どうしで比べた差（比較 − この run）。平均・標準誤差と、良くなった・悪くなった・同じ、の問題数"""
    diffs = [other[qid] - base[qid] for qid in base if qid in other]
    return {"n": len(diffs), "mean_diff": _mean(diffs), "stderr": _stderr(diffs),
            "wins": sum(1 for d in diffs if d > 1e-9), "losses": sum(1 for d in diffs if d < -1e-9),
            "ties": sum(1 for d in diffs if abs(d) <= 1e-9)}


def _bucket_length(n):
    for limit, label in ((0, "0"), (5, "1-5"), (10, "6-10"), (20, "11-20"), (40, "21-40")):
        if n <= limit:
            return label
    return "41+"


def _aggregate_diagnostics(scored):
    """間違い方の集計。1 問ごとの内容は入れず、件数・長さ・位置だけを数える"""
    gold_by_id = _STATE["gold_by_id"]
    causes, pred_len, gold_len = collections.Counter(), collections.Counter(), collections.Counter()
    pred_pos, gold_pos = collections.Counter(), collections.Counter()
    by_gold_pos = collections.defaultdict(list)
    for row in scored["per_question"]:
        item = gold_by_id[row["q_id"]]
        if row["em"] and row["chunk_final"]:
            cause = "correct"
        elif not row.get("ctx_ok", True):
            cause = "retrieval_miss"              # 答えの根拠が資料にそろっていない（比べる問題では、片方だけでもここに入る）
        elif not row["em"] and not row["chunk_final"]:
            cause = "wrong_answer_and_chunk"
        elif not row["em"]:
            cause = "wrong_answer"
        else:
            cause = "wrong_chunk"
        row["cause"] = cause
        causes[cause] += 1
        pred_len[_bucket_length(len(normalize_answer(row["pred_answer"])))] += 1
        gold_len[_bucket_length(len(normalize_answer(item["answers"][0])))] += 1
        if "gold_position" in row:
            gold_key = "absent" if row["gold_position"] is None else str(row["gold_position"])
            gold_pos[gold_key] += 1
            pred_pos["none" if row["pred_position"] is None else str(row["pred_position"])] += 1
            by_gold_pos[gold_key].append(row)
    return {
        "cause_counts": dict(causes),
        "contains_but_not_em": sum(1 for r in scored["per_question"] if r["contains"] and not r["em"]),
        "within_but_not_em": sum(1 for r in scored["per_question"] if r["within"] and not r["em"]),
        "pred_answer_length": dict(pred_len), "gold_answer_length": dict(gold_len),
        "pred_chunk_position": dict(pred_pos),          # モデルが資料の何番目を根拠に選んだか（0 始まり）
        "gold_chunk_position": dict(gold_pos),          # 答えのチャンクが資料の何番目にあったか（absent = 入っていない）
        "by_gold_chunk_position": {key: {"n": len(rows), "ans_em": _mean(float(r["em"]) for r in rows),
                                         "chunk_final": _mean(float(r["chunk_final"]) for r in rows)}
                                   for key, rows in sorted(by_gold_pos.items())},
    }


def _write_failures(g, scored):
    """間違えた問題の一覧を、評価セットのフォルダに保存する（ユーザーが読むためのもの。記録 records/ には入れない）"""
    gold_by_id = _STATE["gold_by_id"]
    rows = []
    for row in scored["per_question"]:
        if row.get("cause") == "correct":
            continue
        item = gold_by_id[row["q_id"]]
        rows.append({"q_id": row["q_id"], "type": row["type"], "cause": row.get("cause"), "question": item["question"],
                     "gold_answers": item["answers"], "pred_answer": row["pred_answer"], "pred_chunk": row["pred_chunk"],
                     "gold_chunks_final": item["gold_chunks_final"], "ctx_has_all_hops": row.get("ctx_has_all_hops")})
    _write_json(os.path.join(g["RUN_DIR"], "eval_failures.json"), rows)
    _write_json(os.path.join(g["RUN_DIR"], "eval_per_question.json"), scored["per_question"])


def _print_metrics_table(rows):
    print("    %-16s %4s %7s %7s %7s %7s %7s %7s %9s %7s" % (
        "設定", "件数", "疑似", "EM", "含む", "根拠", "検索", "無回答", "この run 比", "秒"))
    for row in rows:
        m = row["metrics"]
        vs = row.get("vs_run")
        delta = "%+.3f±%.3f" % (vs["mean_diff"], vs["stderr"]) if vs else ""
        print("    %-16s %4s %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f %9s %7s" % (
            row["name"], row.get("k", ""), m["pseudo_score"], m["ans_em"], m["ans_contains"], m["chunk_final"],
            m.get("ctx_ok", float("nan")), m["abstain"] + m["no_answer"], delta, row.get("seconds", "")))


def finish_run(g):
    """[step8.1 generation] の直後に呼ぶ（疑似評価用のノートブックだけ）。採点して記録を保存する"""
    _check_unchanged(g)
    if _STATE["mode"] != "eval":
        raise RuntimeError("finish_run は疑似評価用のノートブックだけで使う（本番用では、推論セルのあとに何も実行しない）")
    gold = _STATE["gold"]
    executed = {item["q_id"] for item in g["generation_inputs"]}
    unknown = executed - set(_STATE["gold_by_id"])
    if unknown:
        raise RuntimeError("評価セットに無い q_id が %d 件ある。評価セット以外の質問を読み込んでいるので、採点しない" % len(unknown))
    with open(g["SUBMISSION_PATH"], encoding="utf-8") as f:
        submission = json.load(f)
    main_contexts = _STATE.get("main_contexts") or {it["q_id"]: [c["chunk_id"] for c in it["contexts"]]
                                                    for it in g["generation_inputs"]}
    scored = score_submission(submission, gold, contexts=main_contexts, only_ids=executed)
    record = _base_record(g, "eval")
    record.update({
        "eval_set_meta": gold.get("meta"),
        "gold_sha1": gold.get("_sha1"),
        "partial": len(executed) < len(gold["items"]),      # True: 一部の問題だけを実行した（スコア表には載せない）
        "n_gold": len(gold["items"]),
        "n_scored": len(executed),
        "headline_metric": HEADLINE_METRIC,
        "prompt": _prompt_template(g),
        # 実行した [step7.1] のセルのハッシュ。config の GENCONFIG_SHA256（生成時の値）と違えば、Colab 上で書き換えられている
        "genconfig_sha256_executed": _executed_cell_sha256("# [step7.1 generation-config]"),
        "metrics": scored["metrics"],
        "by_type": scored["by_type"],
        "by_answer_kind": scored["by_answer_kind"],
        "by_evidence": scored["by_evidence"],
        "retrieval_diagnostics": _STATE.get("retrieval_diagnostics"),
        "wide_prefix_consistent": _STATE.get("wide_prefix_consistent"),
        "diagnostics": _aggregate_diagnostics(scored),
        "variants": [],
    })
    out = _record_path(g, "eval")
    _write_json(out, record)          # 比較の途中で止まっても本体の採点結果は残るよう、先に一度保存する
    try:
        _write_failures(g, scored)
        with open(os.path.join(g["RUN_DIR"], "これは評価セットの回答_提出しない.txt"), "w", encoding="utf-8") as f:
            f.write("このフォルダの submission.json は、疑似評価（評価セット %s）の回答。Omnicampus には提出しない。\n"
                    % g.get("EVAL_SET"))
    except Exception as e:
        _note_error("eval_failures", e)

    m = scored["metrics"]
    _log("疑似スコア %.3f（±%.3f、%d 問%s）。回答の完全一致 %.3f / 根拠チャンクの一致 %.3f / 答えの根拠が資料にそろっていた割合 %.3f"
         % (m["pseudo_score"], m["pseudo_score_stderr"], m["n"], "。一部だけ" if record["partial"] else "",
            m["ans_em"], m["chunk_final"], m.get("ctx_ok", float("nan"))))

    # 生成設定の比較（同じ検索結果を使い、プロンプト・資料の選び方・並びだけを変える）
    variants = g.get("EVAL_GEN_VARIANTS")
    if variants is None:
        variants = DEFAULT_GEN_VARIANTS + list(g.get("EVAL_GEN_VARIANTS_EXTRA") or [])
    base_scores = {row["q_id"]: row[HEADLINE_METRIC] for row in scored["per_question"]}
    variant_scores = {}
    if _STATE.get("wide") and variants:
        _log("生成設定を比較する（%d 通り）" % len(variants))
        current = dict(g["generator"].sampling)
        for variant in variants:
            overrides = variant.get("sampling") or {}
            if overrides and all(current.get(key) == value for key, value in overrides.items()):
                continue                  # この run の設定と同じ上書きは、比べても同じ結果になるので飛ばす
            try:
                result = _run_variant(g, variant)
                per_question = result.pop("_per_question")
                result["vs_run"] = _paired(base_scores, per_question)     # 同じ問題どうしで比べた、この run との差
                variant_scores[result["name"]] = per_question
                record["variants"].append(result)
            except Exception as e:
                message = "" if isinstance(e, (KeyError, IndexError)) else str(e)[:300]
                record["variants"].append({"name": variant.get("name"), "spec": _jsonable(variant),
                                           "error": "%s: %s" % (type(e).__name__, message)})
            _write_json(out, record)
        try:   # 比較ごとの 1 問単位の点数は、評価セットのフォルダに保存する（記録 records/ には入れない）
            _write_json(os.path.join(g["RUN_DIR"], "eval_variants_per_question.json"),
                        {"headline_metric": HEADLINE_METRIC, "run": base_scores, "variants": variant_scores})
        except Exception as e:
            _note_error("eval_variants", e)
    record["harness_errors"] = _STATE.get("errors", [])
    record["cells"] = [c for c in _STATE.get("cells", [])]
    record["finished_at"] = _now().isoformat(timespec="seconds")
    record["timing"] = _timing()
    _write_json(out, record)

    rows = [{"name": "(この run)", "k": g["CONTEXT_TOP_K"], "metrics": m}]
    rows += [v for v in record["variants"] if "metrics" in v]
    _print_metrics_table(rows)
    for v in record["variants"]:
        if "error" in v:
            print("    %-16s 失敗: %s" % (v["name"], v["error"]))
    _log("記録を保存した: %s" % out)
    _log("[注意] %s は評価セットの回答。Omnicampus には提出しない" % g["SUBMISSION_PATH"])
    try:
        write_score_table(g["EVAL_DIR"])
    except Exception as e:
        _log("スコア表の更新は失敗した（記録は保存済み）: %s: %s" % (type(e).__name__, e))
        try:                                # 失敗したことを記録にも残す（画面を見なくても分かるように）
            _note_error("score_table", e)
            record["harness_errors"] = _STATE.get("errors", [])
            _write_json(out, record)
        except Exception:
            pass
    _STATE["release_on_error"] = False      # ここから先は、手で実行したセルがエラーになってもランタイムを解放しない
    return record


# =====================================================================
# 6. スコア表（Colab 上で記録を集計して Markdown にする。手元では、できた表を README に写すだけ）
# =====================================================================
HEADLINE_NOTES = {
    "score_em_final": "回答の完全一致 × 0.5 + 根拠チャンクの一致 × 0.5",
    "score_em_any": "回答の完全一致 × 0.5 + 根拠チャンクの一致（途中の事実の根拠でも可）× 0.5",
    "score_contains_final": "回答が正解を含む × 0.5 + 根拠チャンクの一致 × 0.5",
    "score_contains_any": "回答が正解を含む × 0.5 + 根拠チャンクの一致（途中の事実の根拠でも可）× 0.5",
    "score_strict": "回答の完全一致と根拠チャンクの一致の両方がそろって 1 点",
    "score_joint": "回答の完全一致 × 0.5 + 回答と根拠の両方の一致 × 0.5",
}


def _fmt(value, digits=3):
    return "—" if value is None else ("%." + str(digits) + "f") % value


def _load_records(records_dir):
    """記録を読む。戻り値は (疑似評価, 本番, 評価セット作成, 採点し直し, 読んだ件数, 最新の記録の時刻)"""
    evals, submits, builds, rescored = {}, {}, [], {}
    n_records, latest = 0, ""
    for name in sorted(os.listdir(records_dir)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(records_dir, name), encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        kind = rec.get("kind")
        finished = str(rec.get("finished_at") or rec.get("built_at") or "")
        if kind in ("eval", "submit", "build_evalset", "rescore"):
            n_records += 1
            latest = max(latest, finished)
        if kind == "eval" and "metrics" in rec and not rec.get("partial"):
            key = (rec.get("run_id"), rec.get("eval_set"))
            if key not in evals or finished > str(evals[key].get("finished_at") or ""):
                evals[key] = rec
        elif kind == "submit":
            run_id = rec.get("run_id")
            if run_id not in submits or finished > str(submits[run_id].get("finished_at") or ""):
                submits[run_id] = rec
        elif kind == "build_evalset":
            builds.append(rec)
        elif kind == "rescore":
            for row in rec.get("rows") or []:
                if "metrics" not in row or row.get("partial"):
                    continue
                key = (row.get("run_id"), row.get("eval_set"))
                if key not in rescored or finished > rescored[key][0]:
                    rescored[key] = (finished, row["metrics"])
    return evals, submits, builds, rescored, n_records, latest


def _load_official(path):
    out = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("run_id"):
                    out[row["run_id"]] = row
    return out


def _submit_status(rec):
    """本番の実行の状態。提出ファイルがあるかどうかと更新時刻だけを見る（中身は読まない）"""
    path = rec.get("submission_path")
    try:
        if path and os.path.isfile(path) and os.path.getsize(path) > 2:
            when = datetime.datetime.fromtimestamp(os.path.getmtime(path), JST).strftime("%m-%d %H:%M")
            return "本番: 提出ファイルあり（%s 更新）" % when
    except Exception:
        pass
    return "本番: 検索まで実行（提出ファイルは未確認）"


def build_score_table(eval_dir):
    records_dir = os.path.join(eval_dir, "records")
    evals, submits, builds, rescored, n_records, latest_record = _load_records(records_dir)
    official = _load_official(os.path.join(records_dir, "official_scores.csv"))
    registry_path = os.path.join(os.path.dirname(os.path.normpath(eval_dir)), "runs", "registry.json")
    runs = []
    if os.path.isfile(registry_path):
        with open(registry_path, encoding="utf-8") as f:
            runs = json.load(f).get("runs", [])
    known = {r["run_id"] for r in runs}
    for run_id in sorted({rid for rid, _ in evals} | set(submits)):
        if run_id not in known:
            runs.append({"run_id": run_id, "title": "（一覧に無い run）"})

    lines = ["集計: %s（記録 %d 件、最新の記録 %s。pseudo_eval %s、疑似スコアの定義 `%s`）"
             % (_now().strftime("%Y-%m-%d %H:%M"), n_records, latest_record[:16].replace("T", " ") or "なし",
                VERSION, HEADLINE_METRIC), ""]
    if builds:
        for build in sorted({b.get("eval_set"): b for b in sorted(builds, key=lambda b: str(b.get("built_at")))}.values(),
                            key=lambda b: str(b.get("eval_set"))):
            meta = build.get("eval_set_meta") or {}
            lines.append("評価セット `%s`: %d 問（%s 作成）。種類別 %s、答えの形 %s。"
                         % (build.get("eval_set"), build.get("eval_set_size", 0), str(build.get("built_at"))[:10],
                            json.dumps(meta.get("by_type"), ensure_ascii=False),
                            json.dumps(meta.get("by_answer_kind"), ensure_ascii=False)))
    else:
        lines.append("評価セット: まだ作られていない（`eval/eval00_build_evalsets.ipynb` の実行待ち）。")
    lines += ["",
              "| run | 内容 | 評価セット | 疑似スコア | 回答の一致 | 根拠の一致 | 答えの根拠が資料にそろっている割合 | 比較した中の最良 | 本番スコア | 本番 − 疑似 | 状態 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for entry in runs:
        run_id = entry["run_id"]
        off = (official.get(run_id, {}).get("official_score") or NOT_YET).strip() or NOT_YET
        status = entry.get("status", "")
        if run_id in submits:
            status = _submit_status(submits[run_id])
        keys = sorted((key for key in evals if key[0] == run_id), key=lambda key: str(key[1]))
        if not keys:
            lines.append("| %s | %s | — | — | — | — | — | — | %s | %s | %s |"
                         % (run_id, entry.get("title", ""), off, NOT_YET if off == NOT_YET else "—", status))
            continue
        for key in keys:
            rec = evals[key]
            m, note = rec["metrics"], ""
            if key in rescored and rescored[key][0] > str(rec.get("finished_at") or ""):
                m, note = rescored[key][1], "（採点し直し）"
            score = m.get(HEADLINE_METRIC)
            stderr = m.get(HEADLINE_METRIC + "_stderr")
            if stderr is None and rec.get("headline_metric") == HEADLINE_METRIC:
                stderr = m.get("pseudo_score_stderr")
            pseudo = "%s%s（%d 問）%s" % (_fmt(score), "" if stderr is None else " ± " + _fmt(stderr), m.get("n", 0), note)
            done = [v for v in rec.get("variants", []) if "metrics" in v and v["metrics"].get(HEADLINE_METRIC) is not None]
            if done:
                top = max(done, key=lambda v: v["metrics"][HEADLINE_METRIC])
                best = "%s（%s）%s" % (_fmt(top["metrics"][HEADLINE_METRIC]), top["name"], "※採点し直し前" if note else "")
            else:
                best = "—"
            try:
                gap = "%+.3f" % (float(off) - score)
            except (TypeError, ValueError):
                gap = NOT_YET if off == NOT_YET else "—"
            row_status = "疑似評価済み" + (" / " + status if run_id in submits else "")
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                         % (run_id, entry.get("title", ""), key[1], pseudo, _fmt(m.get("ans_em")),
                            _fmt(m.get("chunk_final")), _fmt(m.get("ctx_ok", m.get("ctx_has_final"))), best, off, gap,
                            row_status))
    lines += ["",
              "- 疑似スコア = 評価セットでの「%s」の平均。± は標準誤差。"
              % HEADLINE_NOTES.get(HEADLINE_METRIC, HEADLINE_METRIC),
              "- 「比較した中の最良」は、同じ検索結果でプロンプトや資料の選び方を変えた中の最高点。"
              "何通りも試した中の最高なので、偶然で高く出やすい（この run との差は記録の vs_run で確かめる）。",
              "- 本番スコアは Omnicampus でユーザーが取得する。示されるまで「未入手」と記録する。"]
    return "\n".join(lines)


def write_score_table(eval_dir):
    table = build_score_table(eval_dir)
    path = os.path.join(eval_dir, "records", "score_table.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    return path


# =====================================================================
# 7. 再採点（eval10_rescore.ipynb から使う）
# =====================================================================
def rescore_run(eval_dir, eval_set, run_id):
    """保存済みの回答（submission.json）と検索結果（eval_contexts.json）から採点し直す。
    採点するのは、回答が保存されている問題だけ（回答生成の途中で止まった run は「一部」として扱う）"""
    gold = load_gold(eval_dir, eval_set)
    run_dir = os.path.join(eval_dir, "sets", eval_set, run_id)
    with open(os.path.join(run_dir, "submission.json"), encoding="utf-8") as f:
        submission = json.load(f)
    answered = {row["q_id"] for row in submission}
    contexts = None
    ctx_path = os.path.join(run_dir, "eval_contexts.json")
    if os.path.isfile(ctx_path):
        with open(ctx_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("gold_sha1") and saved["gold_sha1"] != gold["_sha1"]:
            raise ValueError("この回答は、いまとは内容の違う評価セットで作られている（評価セットを作り直した）。採点し直せない")
        contexts = saved.get("main") or {qid: ids[:saved["main_k"]] for qid, ids in saved["wide"].items()}
    unknown = answered - {item["q_id"] for item in gold["items"]}
    if unknown:
        raise ValueError("評価セットに無い q_id が %d 件ある" % len(unknown))
    scored = score_submission(submission, gold, contexts=contexts, only_ids=answered)
    scored["partial"] = len(answered) < len(gold["items"])
    return scored
