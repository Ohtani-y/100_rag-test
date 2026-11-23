# -*- coding: utf-8 -*-
"""回答生成モデル（Qwen/Qwen3.5-0.8B）の追加学習で共通に使う部品。

Colab 上でだけ実行する（手元では実行しない。ルール 6.2）。
記録とログには、件数・時間・メモリ・損失などの集計値だけを書く。質問・回答・資料の中身は書かない。
"""
import datetime
import json
import os
import re
import time
import unicodedata

JST = datetime.timezone(datetime.timedelta(hours=9))
BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"     # 配布ノートブックの [step7.1] と同じ
HF_DATA_REPO = "bumbuboon/llm-course-final-2026"
HF_DATA_REVISION = "main"

# LoRA を付ける層。言語モデルの部分（注意機構・線形注意・MLP）だけで、画像の部分（visual）と MTP（mtp）には付けない。
# peft は、モジュールの名前全体がこの正規表現に一致するかで判定する（名前の前の部分は、transformers の版で変わりうるので固定しない）
LORA_TARGET_REGEX = (r"(?!.*(visual|mtp)).*layers\.\d+\."
                     r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                     r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                     r"|mlp\.(gate_proj|up_proj|down_proj))")
WEIGHT_PREFIX = "model.language_model."      # 重みファイルでの、言語モデルの層の名前の前の部分


def now():
    return datetime.datetime.now(JST)


def stamp():
    return now().strftime("%Y%m%d-%H%M%S")


def write_json(path, value):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


class ProgressLog:
    """進み具合を Drive のログ（eval/records/logs/ の下）に 1 行ずつ書く。見張り（watch_drive.sh）が読む"""

    def __init__(self, path):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def note(self, event, **fields):
        entry = dict({"event": event, "time": now().isoformat(timespec="seconds")}, **fields)
        print("[train]", json.dumps(entry, ensure_ascii=False), flush=True)
        if not self.path:
            return
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass


def safe_error(err):
    """エラーの文言を記録に残してよい形にする。KeyError・IndexError の文言はキーそのもの（質問文のことがある）なので残さない"""
    if isinstance(err, (KeyError, IndexError)):
        return type(err).__name__
    return "%s: %s" % (type(err).__name__, str(err)[:300])


# ---------------------------------------------------------------------
# 配布ノートブックと同じ書式（学習の入力を、推論のときと同じ形にするため）
# ---------------------------------------------------------------------
def answer_prompt(question, contexts):
    """配布ノートブックの [step7.1 generation-config] の answer_prompt と同じ文面"""
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )


def answer_schema(contexts):
    """配布ノートブックの [step7.2 generator] の answer_schema と同じ"""
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "chunk_id": {"enum": [c["chunk_id"] for c in contexts] + [None]},
        },
        "required": ["answer", "chunk_id"],
        "additionalProperties": False,
    }


def parse_answer(raw):
    """配布ノートブックの [step7.2 generator] の parse_answer と同じ"""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        answer, cid = None, None
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except json.JSONDecodeError:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid


_BRACKETS = "「」『』【】〈〉《》〔〕[]()\"'“”‘’`"
_EDGE_PUNCT = "。.、,!?・:;~-"


def normalize_answer(text):
    """回答の表記ゆれを吸収する。eval/pseudo_eval.py の normalize_answer と同じ（疑似評価と同じ基準で一致を数えるため）"""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = re.sub(r"\s+", "", s)
    for ch in _BRACKETS:
        s = s.replace(ch, "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return s.strip(_EDGE_PUNCT)


def target_text(answer, chunk_id):
    """学習で覚えさせる出力（配布コードの形式どおりの JSON 1 つ）"""
    return json.dumps({"answer": answer, "chunk_id": chunk_id}, ensure_ascii=False)


# ---------------------------------------------------------------------
# 配布チャンク
# ---------------------------------------------------------------------
def download_chunks(local_data):
    """配布チャンクと、chunk_id から位置を引く表だけを取得する（質問は取得しない）"""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import huggingface_hub.constants as hf_constants
    hf_constants.HF_HUB_DISABLE_XET = True
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=HF_DATA_REPO, repo_type="dataset", revision=HF_DATA_REVISION, local_dir=local_data,
                      allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"], max_workers=4)


class ChunkStore:
    """配布チャンクを chunk_id で取り出す（配布ノートブックの get_chunks と同じ方法）"""

    def __init__(self, local_data):
        import numpy as np
        self.chunks_dir = os.path.join(local_data, "data", "chunks")
        self.files = sorted(f for f in os.listdir(self.chunks_dir) if f.startswith("chunks-") and f.endswith(".jsonl"))
        self.offsets = np.load(os.path.join(local_data, "index", "chunk_offsets.npy"))
        self.handles = {}

    def __len__(self):
        return len(self.offsets)

    def get(self, chunk_ids):
        out = []
        for cid in chunk_ids:
            file_no, offset, length = self.offsets[int(cid)]
            name = self.files[int(file_no)]
            if name not in self.handles:
                self.handles[name] = open(os.path.join(self.chunks_dir, name), "rb")
            fh = self.handles[name]
            fh.seek(int(offset))
            chunk = json.loads(fh.read(int(length)))
            out.append({"chunk_id": chunk["chunk_id"], "title": chunk["title"], "text": chunk["text"]})
        return out


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def minutes(self):
        return round((time.time() - self.t0) / 60, 2)
