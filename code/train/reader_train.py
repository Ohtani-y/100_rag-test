# -*- coding: utf-8 -*-
"""回答生成モデル（Qwen/Qwen3.5-0.8B）の追加学習（LoRA → 統合）。Colab 上でだけ実行する。

    python -B reader_train.py build  --data <trainq_v1__runXXX.jsonl> --prompt p3 --k 5 --out <dir>
    python -B reader_train.py train  --dir <dir> [--epochs 1 --batch 4 --lr 2e-4 --r 16 --alpha 32]
    python -B reader_train.py merge  --dir <dir>
    python -B reader_train.py evaldev --dir <dir>
    python -B reader_train.py upload --dir <dir> --repo-name <name>

学習データは、data ノートブックが書き出した「本番と同じ検索で取れた資料と正解の組」（train/data/）だけを使う。
問題は使用可能データセット（auto-wiki-qa・JEMHopQA）のうち評価セットに入れなかったもの。評価セットの問題は使わない。
資料に答えが無い問題は学習に使わない（「資料に答えが無くても何か答える」癖をつけないため。使用可能データセット一覧の推奨）。
記録には集計値だけを書く（質問・回答・資料の中身は書かない）。
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
import unicodedata

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_common as lc  # noqa: E402
import lora00_feasibility as feas  # noqa: E402

# 推論で使うプロンプト。run ノートブックの [step7.1] と同じ文面にする（_tools/cells/ の同名のファイルから読む）
PROMPT_FILES = {"baseline": None, "p3": "prompt_p3.py", "p3y": "prompt_p3y.py"}
DEV_FRACTION = 0.05


def load_prompt(name, tools_cells_dir):
    if name == "baseline":
        return lc.answer_prompt
    namespace = {}
    with open(os.path.join(tools_cells_dir, PROMPT_FILES[name]), encoding="utf-8") as f:
        exec(compile(f.read(), PROMPT_FILES[name], "exec"), namespace)      # 関数の定義だけのファイル
    return namespace["answer_prompt"]


norm = lc.normalize_answer          # 疑似評価（eval/pseudo_eval.py）と同じ正規化
YES_NO = {"はい", "いいえ", "yes", "no"}


def pick_answer(answers):
    """学習で覚えさせる回答の表記。YES / NO は日本語の別表記（はい / いいえ）があればそちらにする"""
    first = str(answers[0])
    if first.strip().upper() in ("YES", "NO"):
        for alt in answers[1:]:
            if alt in ("はい", "いいえ"):
                return alt
    return first


def _contains_answer(text, answer):
    """資料の本文（正規化済み）に答えが書かれているか。数字で始まる・終わる答えは、より長い数の一部（1949 の中の 49 など）を除く"""
    if not (answer[0].isdigit() or answer[-1].isdigit()):
        return answer in text
    return re.search(r"(?<!\d)" + re.escape(answer) + r"(?!\d)", text) is not None


def target_chunk(row, contexts, final_hop_sets=None):
    """学習で覚えさせる根拠チャンク。戻り値は (chunk_id, 理由)。資料から答えを決められない問題は (None, 理由) で、学習に使わない。

    gold    : 正解のチャンクが資料にある（比べる問題では、答えの根拠になる事実すべての根拠がそろっている。疑似評価の ctx_ok と同じ）
    contains: 正解のチャンクは無いが、答えが書かれた資料がある（1 段の問題・たどる問題で、答えがはっきりした語句のときだけ）
    final_hop_sets: 答えの根拠になる事実ごとの根拠チャンクの集合（学習用の問題集の gold.json の hops・final_hops から作る）
    """
    gold = set(row["gold_chunks_final"])
    hits = [c for c in contexts if c["chunk_id"] in gold]
    comparison = row.get("type") == "comparison"
    if comparison:
        ids = {c["chunk_id"] for c in contexts}
        if final_hop_sets:
            complete = all(ids & s for s in final_hop_sets)
        else:                                     # 事実ごとの情報が無いときは、根拠のある記事が 2 つ以上あるかで代える
            complete = len({c["title"] for c in hits}) >= 2
        if hits and complete:
            return hits[0]["chunk_id"], "gold"
        return None, "comparison_incomplete" if hits else "no_gold_in_contexts"
    if hits:
        return hits[0]["chunk_id"], "gold"
    answer = norm(pick_answer(row["answers"]))
    if answer in YES_NO or len(answer) < 2 or (answer.isdigit() and len(answer) < 3) or answer in norm(row["question"]):
        return None, "no_gold_in_contexts"       # はい/いいえ・短い数字・質問に出てくる語句は、本文との一致では根拠を決められない
    for c in contexts:
        if _contains_answer(norm(c["text"]), answer):
            return c["chunk_id"], "contains"
    return None, "no_answer_in_contexts"


# ---------------------------------------------------------------------
# build: 学習データ（プロンプトと、覚えさせる出力）を作る
# ---------------------------------------------------------------------
def cmd_build(args):
    prompt_fn = load_prompt(args.prompt, args.cells_dir)
    rows, seen, n_duplicate = [], set(), 0
    for path in args.data:          # 複数のファイル（問題集を分けて書き出したもの）をつなぐ。同じ q_id は最初の 1 つだけ使う
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["q_id"] in seen:
                    n_duplicate += 1
                    continue
                seen.add(row["q_id"])
                rows.append(row)
    hop_sets = {}
    for path in args.gold:      # 学習用の問題集の正解（評価セットではない）。事実ごとの根拠チャンクを、比べる問題の判定に使う
        with open(path, encoding="utf-8") as f:
            for it in json.load(f)["items"]:
                hops = it.get("hops") or []
                hop_sets.setdefault(it["q_id"], [set(hops[i].get("chunks", [])) for i in (it.get("final_hops") or [])
                                                 if 0 <= i < len(hops)])
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_dev = max(20, int(len(rows) * DEV_FRACTION))
    # dev（学習に使わずに確かめる問題）は、--dev-exclude の問題集にない問題から選ぶ（前のモデルが学習した問題を dev に入れると、
    # 前のモデルとの比べ方が公平でなくなるため）。指定が無ければ、並べ替えた先頭の n_dev 問（v1・v2 と同じ選び方）
    dev_excluded = set()
    for path in args.dev_exclude:
        with open(path, encoding="utf-8") as f:
            dev_excluded.update(it["q_id"] for it in json.load(f)["items"])
    dev_ids = set()
    for row in rows:
        if len(dev_ids) >= n_dev:
            break
        if row["q_id"] not in dev_excluded:
            dev_ids.add(row["q_id"])
    # 学習の例の一部（--aug-frac の割合）だけ、資料の並びを入れ替え、資料の数を変える（--k-choices から選ぶ）。
    # 推論で資料の並び（2 段階目の資料が 4・5 番目に来る、など）が変わっても崩れないようにするため。
    # ほかの学習の例と dev は、推論と同じ形（検索の順の先頭 k 件）にする
    k_choices = [int(x) for x in args.k_choices.split(",")] if args.k_choices else [args.k]
    stats = {"rows": len(rows), "by_reason": {}, "by_source": {}, "by_reason_type": {}, "k_used": {},
             "augmented": 0, "aug_frac": args.aug_frac, "k_choices": k_choices}
    out = {"train": [], "dev": []}
    for row in rows:
        is_dev = row["q_id"] in dev_ids
        augmented = (not is_dev) and args.aug_frac > 0 and rng.random() < args.aug_frac
        k = rng.choice(k_choices) if augmented else args.k
        contexts = list(row["contexts"][:k])
        if augmented:
            rng.shuffle(contexts)
        cid, reason = target_chunk(row, contexts, hop_sets.get(row["q_id"]))
        stats["by_reason"][reason] = stats["by_reason"].get(reason, 0) + 1
        key = "%s/%s" % (reason, row.get("type") or "?")
        stats["by_reason_type"][key] = stats["by_reason_type"].get(key, 0) + 1
        if cid is None:
            continue
        split = "dev" if is_dev else "train"
        stats["k_used"][str(k)] = stats["k_used"].get(str(k), 0) + 1
        stats["augmented"] += augmented
        stats["by_source"][row.get("source") or "?"] = stats["by_source"].get(row.get("source") or "?", 0) + 1
        out[split].append({"q_id": row["q_id"], "prompt": prompt_fn(row["question"], contexts), "contexts": contexts,
                           "target": lc.target_text(pick_answer(row["answers"]), cid), "answers": row["answers"],
                           "gold_chunks_final": row["gold_chunks_final"], "target_chunk": cid, "reason": reason,
                           "augmented": augmented})
    os.makedirs(args.out, exist_ok=True)
    for split, items in out.items():
        with open(os.path.join(args.out, split + ".jsonl"), "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats.update({"train": len(out["train"]), "dev": len(out["dev"]), "prompt": args.prompt, "k": args.k,
                  "data": [os.path.basename(p) for p in args.data], "duplicate_q_ids": n_duplicate,
                  "dev_excluded_sets": [os.path.basename(os.path.dirname(p)) for p in args.dev_exclude],
                  "dev_candidates_excluded": len(dev_excluded)})
    lc.write_json(os.path.join(args.out, "build.json"), stats)


# ---------------------------------------------------------------------
# train: LoRA の学習
# ---------------------------------------------------------------------
def cmd_train(args):
    """LoRA の学習。止まっても続きから再開できるように、Drive（--save-dir）の 2 つの枠（ckpt_a・ckpt_b）へ交互に、
    途中の adapter と最適化の状態を保存する（書き込みの途中で止まっても、もう片方の枠は無事に残る）。
    終了コード 75 は「保存してから止めた（--resume で続きから再開できる）」という意味（空きメモリ不足・最後の保存の失敗）"""
    import fcntl
    import gc
    import hashlib
    import shutil
    import psutil
    import torch
    import transformers
    import peft
    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    log = lc.ProgressLog(args.log)
    os.makedirs(args.dir, exist_ok=True)
    # 同じランタイムで学習のプロセスが 2 つ動かないようにする（中断したセルから取り残されたプロセスがあるときなど）
    lock_file = open(os.path.join(args.dir, "train.lock"), "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise RuntimeError("同じランタイムで、別の学習のプロセスが動いている。ランタイムを再起動してから実行し直すこと")
    tokenizer = AutoTokenizer.from_pretrained(lc.BASE_MODEL, revision=lc.BASE_REVISION)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_id
    train_path = os.path.join(args.dir, "train.jsonl")
    with open(train_path, "rb") as f:
        data_sha1 = hashlib.sha1(f.read()).hexdigest()
    with open(train_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    n_rows = len(rows)
    encoded = [e for e in (feas.encode(tokenizer, r, args.max_len, end_id) for r in rows) if e is not None]
    del rows
    if not encoded:
        raise RuntimeError("学習の例が無い")
    rng = random.Random(args.seed)

    def padded(n):
        """詰め物込みの長さ。64 の倍数にそろえる（入力の形の種類を減らし、メモリの断片化や計算の準備のやり直しを抑える）"""
        return -(-n // 64) * 64

    # 長さの近いものをまとめてバッチにする（詰め物を減らす）。1 バッチの詰め物込みのトークン数に上限を設ける
    # （v1 は 2 回とも、同じ 351〜375 ステップ目のあたりで止まった。長い入力が重なるバッチが疑わしい）
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1]))
    batches, current, width = [], [], 0
    for i in order:
        w = padded(len(encoded[i][0]) + len(encoded[i][1]))
        if current and (len(current) >= args.batch or max(width, w) * (len(current) + 1) > args.max_batch_tokens):
            batches.append(current)
            current, width = [], 0
        current.append(i)
        width = max(width, w)
    if current:
        batches.append(current)
    # バッチの順番は、エポックごとに決まった乱数で並べ替える（再開したときも同じ順番になる）
    schedule = []
    for epoch in range(args.epochs):
        epoch_batches = list(batches)
        rng.shuffle(epoch_batches)
        schedule += [(epoch, b) for b in epoch_batches]
    total_steps = len(schedule)
    # 再開してよいかの照合に使う「この学習の指紋」（学習データの中身・学習の設定・学習のコードから作る。
    # コードを直したら、古い枠からは再開しない）
    code = hashlib.sha1()
    for name in ("reader_train.py", "lora_common.py", "lora00_feasibility.py"):
        with open(os.path.join(HERE, name), "rb") as f:
            code.update(f.read())
    settings = {"data_sha1": data_sha1, "code_sha1": code.hexdigest(), "n": len(encoded),
                "batch_sizes": [len(b) for b in batches], "epochs": args.epochs, "seed": args.seed, "lr": args.lr,
                "r": args.r, "alpha": args.alpha, "batch": args.batch, "max_len": args.max_len,
                "max_batch_tokens": args.max_batch_tokens, "base_dtype": args.base_dtype}
    fingerprint = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    size_hist = {}
    for b in batches:
        size_hist[str(len(b))] = size_hist.get(str(len(b)), 0) + 1
    result = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
              "n_examples": len(encoded), "n_skipped_too_long": n_rows - len(encoded), "batch": args.batch,
              "max_batch_tokens": args.max_batch_tokens, "batch_sizes": size_hist, "epochs": args.epochs,
              "total_steps": total_steps, "lr": args.lr, "r": args.r, "alpha": args.alpha, "base_dtype": args.base_dtype,
              "fingerprint": fingerprint, "log": []}
    log.note("reader_train_data", ok=True, n=len(encoded), batches_per_epoch=len(batches), total_steps=total_steps,
             batch_sizes=size_hist, max_width=max(padded(len(p) + len(t)) for p, t in encoded), fingerprint=fingerprint)

    timer = lc.Timer()
    model, cls_name = feas.load_base_model(torch, torch.float32 if args.base_dtype == "float32" else torch.float16)
    model.to("cuda")
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
                        target_modules=lc.LORA_TARGET_REGEX, task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    n_wrapped = sum(1 for _, m in model.named_modules() if hasattr(m, "lora_A") and len(getattr(m, "lora_A")) > 0)
    result["lora_modules"] = n_wrapped
    log.note("reader_train_model", ok=n_wrapped == 150, lora_modules=n_wrapped, load_min=timer.minutes())

    warmup = max(1, int(total_steps * 0.03))

    def make_optimizer():
        o = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
        s = torch.optim.lr_scheduler.LambdaLR(
            o, lambda k: min(1.0, (k + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, k / max(1, total_steps)))))
        return o, s, torch.amp.GradScaler("cuda")

    opt, sched, scaler = make_optimizer()
    proc = psutil.Process()
    st = {"step": 0, "skipped": 0, "oom_skipped": 0, "crash_skipped": 0, "nonfinite_loss": 0, "fallback_calls": 0,
          "last_loss": None, "slot": None}
    slots = ("ckpt_a", "ckpt_b")

    def slot_info(name):
        try:
            with open(os.path.join(args.save_dir, name, "slot.json"), encoding="utf-8") as f:
                info = json.load(f)
        except (OSError, ValueError):
            return None
        return info if info.get("fingerprint") == fingerprint else None

    # 途中から再開する。同じ指紋で保存した枠のうち、中身（train_state.pt）が slot.json と合うものの中で最も進んだものを使う
    start_step = 0
    if args.resume and args.save_dir:
        found = sorted((i for i in (slot_info(s) for s in slots) if i), key=lambda i: -int(i["step"]))
        initial = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad} if found else {}
        for info in found:
            slot_dir = os.path.join(args.save_dir, info["slot"])
            try:
                saved = torch.load(os.path.join(slot_dir, "train_state.pt"), map_location="cpu")
                if saved.get("fingerprint") != fingerprint or int(saved.get("step", -1)) != int(info["step"]):
                    raise RuntimeError("枠の中身（%s ステップ目）が slot.json（%s ステップ目）と合わない"
                                       % (saved.get("step"), info["step"]))
                loaded = set_peft_model_state_dict(model, saved["adapter"])
                unexpected = list(getattr(loaded, "unexpected_keys", None) or [])
                if unexpected:
                    raise RuntimeError("adapter の重みの名前が合わない（%d 個）" % len(unexpected))
                opt.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])
            except Exception as e:
                log.note("reader_train_resume_slot_failed", ok=False, slot=info["slot"], step=info["step"],
                         error=lc.safe_error(e))
                continue
            start_step = int(info["step"])
            for key in ("skipped", "oom_skipped", "crash_skipped", "nonfinite_loss", "fallback_calls", "last_loss"):
                if key in info:
                    st[key] = info[key]
            st["slot"] = info["slot"]
            break
        if found and start_step == 0:
            # どの枠も読み込めなかった。読み込みの途中で変わったかもしれない重みと最適化の状態を、学習の初めに戻す
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in initial:
                        p.copy_(initial[n].to(p.device, p.dtype))
            opt, sched, scaler = make_optimizer()
        del initial
        saved = None          # 読み込んだ枠の中身（約 120MB）を手放す
        for _ in range(start_step):
            sched.step()
        log.note("reader_train_resume", ok=True, from_step=start_step, of=total_steps,
                 slots_found=[i["step"] for i in found])
    st["step"] = start_step

    # 手元のディスクに、いま学習しているバッチを書いておく。プロセスが強制終了されたとき、次の試行がどのバッチで止まったかを知るため。
    # 同じバッチで 2 回止まったら、そのバッチは飛ばす。止まった回数は Drive にも写す（ランタイムを解放しても残るように）
    progress_path = os.path.join(args.dir, "progress.json")
    crash_path = os.path.join(args.save_dir, "crashes.json") if args.save_dir else ""
    crashes = {}
    if args.resume:
        for path in (crash_path, progress_path):
            if not path or not os.path.isfile(path):
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    saved_counts = json.load(f)
            except (OSError, ValueError):
                continue
            if saved_counts.get("fingerprint") != fingerprint:
                continue
            for k, v in (saved_counts.get("crashes") or {}).items():
                crashes[int(k)] = max(crashes.get(int(k), 0), int(v))
            if path == progress_path and saved_counts.get("running") is not None:
                k = int(saved_counts["running"])
                crashes[k] = crashes.get(k, 0) + 1
                log.note("reader_train_crash_seen", ok=False, step=k + 1, times=crashes[k])
        if crashes and crash_path:
            try:
                lc.write_json(crash_path, {"fingerprint": fingerprint, "crashes": {str(k): v for k, v in crashes.items()}})
            except OSError as e:
                log.note("reader_train_crash_record_failed", ok=False, error=lc.safe_error(e))
    crash_skip = {k for k, v in crashes.items() if v >= 2}

    def write_progress(running):
        lc.write_json(progress_path, {"fingerprint": fingerprint, "running": running,
                                      "crashes": {str(k): v for k, v in crashes.items()}})

    def write_slot(label, local):
        slot = slots[1] if st["slot"] == slots[0] else slots[0]
        dst = os.path.join(args.save_dir, slot)
        os.makedirs(dst, exist_ok=True)
        # 書き込みの途中で止まったときに、この枠を再開に使わないよう、先に印を消す（ファイルは消さずに上書きする）
        lc.write_json(os.path.join(dst, "slot.json"), {"fingerprint": None, "writing": True})
        for name in os.listdir(local):
            shutil.copy2(os.path.join(local, name), os.path.join(dst, name))
        # 再開に使う中身は、この 1 つのファイルにまとめる（指紋とステップ数も入れて、slot.json と照合する。
        # Drive への書き込みは後から順不同で届くことがあるので、ファイルをまたいだ書き込みの順序には頼らない）
        torch.save({"fingerprint": fingerprint, "step": st["step"],
                    "adapter": {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
                    "optimizer": opt.state_dict(), "scaler": scaler.state_dict()}, os.path.join(dst, "train_state.pt"))
        info = {"label": label, "slot": slot, "step": st["step"], "of": total_steps, "fingerprint": fingerprint,
                "skipped": st["skipped"], "oom_skipped": st["oom_skipped"], "crash_skipped": st["crash_skipped"],
                "nonfinite_loss": st["nonfinite_loss"], "fallback_calls": st["fallback_calls"],
                "last_loss": st["last_loss"], "time": lc.now().isoformat(timespec="seconds")}
        lc.write_json(os.path.join(dst, "slot.json"), info)
        lc.write_json(os.path.join(args.save_dir, "checkpoint.json"), info)
        st["slot"] = slot
        if label == "final":
            final_dir = os.path.join(args.save_dir, "adapter")        # 統合し直し（remerge.py）が読む場所
            os.makedirs(final_dir, exist_ok=True)
            for name in os.listdir(local):
                shutil.copy2(os.path.join(local, name), os.path.join(final_dir, name))
            lc.write_json(os.path.join(final_dir, "slot.json"), info)

    def save_checkpoint(label):
        """adapter を手元に保存し、Drive の枠（いま使っていないほう）に写す。Drive への書き込みが一時的に失敗したら、
        少し待って 3 回まで試す。戻り値は成否（失敗しても、いま使っている枠はそのまま残る）"""
        local = os.path.join(args.dir, "adapter")
        model.save_pretrained(local)
        if not args.save_dir:
            return True
        for attempt in range(1, 4):
            try:
                write_slot(label, local)
                return True
            except (OSError, RuntimeError) as e:
                log.note("reader_train_save_failed", ok=False, label=label, attempt=attempt, error=lc.safe_error(e))
                time.sleep(15 * attempt)
        return False

    model.train()
    t_start = time.time()
    t_window = time.time()
    window, window_skipped, window_steps = [], 0, 0
    skipped_at_start = st["skipped"]
    min_free = args.min_free_ram_gb * 2 ** 30
    for index in range(start_step, total_steps):
        epoch, batch = schedule[index]
        crash_skipped = index in crash_skip
        if crash_skipped:
            # 2 回続けてプロセスごと止まったバッチは飛ばす（このあとすぐに保存して、再開の位置をこのバッチの先にする）
            st["crash_skipped"] += 1
            log.note("reader_train_crash_skip", ok=True, step=index + 1, batch=len(batch))
        else:
            write_progress(index)
            seqs = [encoded[i][0] + encoded[i][1] for i in batch]
            width = padded(max(len(s) for s in seqs))
            oom = False
            out = logits = target = loss = ids = mask = labels = None
            try:
                ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
                mask = torch.zeros((len(seqs), width), dtype=torch.long)
                labels = torch.full((len(seqs), width), -100, dtype=torch.long)
                for j, i in enumerate(batch):
                    p, t = encoded[i]
                    n = len(p) + len(t)
                    ids[j, width - n:] = torch.tensor(p + t)          # 左に詰め物をする（最後の位置がそろう）
                    mask[j, width - n:] = 1
                    labels[j, width - len(t):] = torch.tensor(t)
                ids, mask, labels = ids.cuda(), mask.cuda(), labels.cuda()
                # 損失を計算する末尾の長さ（16 の倍数にそろえる。余分な位置の正解は -100 なので損失に入らない）
                n_keep = min(width, -(-(int((labels != -100).sum(dim=1).max().item()) + 1) // 16) * 16)
                with torch.autocast("cuda", dtype=torch.float16):
                    try:
                        out = model(input_ids=ids, attention_mask=mask, logits_to_keep=n_keep)
                    except TypeError:
                        st["fallback_calls"] += 1
                        out = model(input_ids=ids, attention_mask=mask)
                logits = out.logits[:, -n_keep:-1, :].float()
                target = labels[:, -(n_keep - 1):]
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                                                         ignore_index=-100)
                scaler.scale(loss).backward()
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:
                # GPU のメモリが足りないバッチは飛ばして続ける（数が多ければ止める）。後始末は except の外で行う
                # （except の中では、例外が途中の計算の参照を持ったままなので、メモリが空かない）
                out = logits = target = loss = ids = mask = labels = None
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                st["oom_skipped"] += 1
                log.note("reader_train_oom_skip", ok=True, step=index + 1, batch=len(batch), width=width)
                if st["oom_skipped"] > 20:
                    raise RuntimeError("GPU のメモリ不足で飛ばしたバッチが多すぎる（%d）" % st["oom_skipped"])
            else:
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if not torch.isfinite(grad_norm):
                    # 勾配があふれたステップは、GradScaler が更新を飛ばす（何も言わずに飛ばし続けると学習が進まないので数える）
                    st["skipped"] += 1
                    window_skipped += 1
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                loss_value = float(loss.item())
                if math.isfinite(loss_value):
                    window.append(loss_value)
                else:
                    # 損失が有限でないステップは、GradScaler が更新を飛ばしている（重みは変わらない）。平均には入れずに数える。
                    # 続くときは、上の「飛ばしたステップが多すぎる」の確認で止まる
                    st["nonfinite_loss"] += 1
                out = logits = target = loss = ids = mask = labels = None
        sched.step()
        st["step"] = step = index + 1
        window_steps += 1
        if not crash_skipped:
            write_progress(None)
        if step % 25 == 0 or step == total_steps or step == start_step + 1:
            gc.collect()
            mean_loss = sum(window) / len(window) if window else None
            if mean_loss is not None:
                st["last_loss"] = round(mean_loss, 4)
            entry = {"step": step, "of": total_steps, "epoch": epoch,
                     "loss": None if mean_loss is None else round(mean_loss, 4),
                     "skipped": window_skipped, "oom_skipped": st["oom_skipped"], "crash_skipped": st["crash_skipped"],
                     "nonfinite_loss": st["nonfinite_loss"], "lr": round(sched.get_last_lr()[0], 7),
                     "minutes": round((time.time() - t_start) / 60, 1),
                     "sec_per_step": round((time.time() - t_window) / max(1, window_steps), 2),
                     "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                     "vram_reserved_gb": round(torch.cuda.memory_reserved() / 2 ** 30, 2),
                     "rss_gb": round(proc.memory_info().rss / 2 ** 30, 2),
                     "ram_available_gb": round(psutil.virtual_memory().available / 2 ** 30, 2),
                     "fallback_calls": st["fallback_calls"]}
            result["log"].append(entry)
            log.note("reader_train_step", ok=True, **entry)
            window, window_skipped, window_steps, t_window = [], 0, 0, time.time()
            # 最初の数ステップは、GradScaler が倍率を下げる間に飛ばすのが普通なので、その分の余裕（20）を見る
            done = step - start_step
            if done >= 200 and st["skipped"] - skipped_at_start > max(20, 0.05 * done):
                raise RuntimeError("勾配のあふれで更新を飛ばしたステップが多すぎる（%d / %d）"
                                   % (st["skipped"] - skipped_at_start, done))
        if step < total_steps and (crash_skipped or (args.save_every and step % args.save_every == 0)):
            save_checkpoint(("skip_step%d" if crash_skipped else "step%d") % step)
        if args.save_dir and args.epochs > 1 and step < total_steps and step % len(batches) == 0:
            # エポックの終わりの adapter を別に残す（あとで、どのエポックのモデルがよいかを比べられるように）
            epoch_dir = os.path.join(args.save_dir, "epoch%d" % (step // len(batches)))
            try:
                model.save_pretrained(epoch_dir)
                log.note("reader_train_epoch_saved", ok=True, step=step, epoch=step // len(batches), dir=epoch_dir)
            except Exception as e:      # 任意の控えなので、どんな失敗（safetensors の書き込みエラーなど）でも学習は続ける
                log.note("reader_train_epoch_save_failed", ok=False, step=step, error=lc.safe_error(e))
        if step < total_steps and psutil.virtual_memory().available < min_free:
            # 空きメモリが少ない。強制終了される前に保存して止める（ノートブックが新しいプロセスで続きから再開する）
            save_checkpoint("low_ram_step%d" % step)
            log.note("reader_train_low_ram", ok=True, step=step, rss_gb=round(proc.memory_info().rss / 2 ** 30, 2),
                     ram_available_gb=round(psutil.virtual_memory().available / 2 ** 30, 2))
            sys.exit(75)
    write_progress(None)
    result["train_minutes"] = round((time.time() - t_start) / 60, 1)
    result.update({"skipped_steps": st["skipped"], "oom_skipped": st["oom_skipped"], "crash_skipped": st["crash_skipped"],
                   "nonfinite_loss": st["nonfinite_loss"], "fallback_calls": st["fallback_calls"],
                   "resumed_from": start_step})
    # 学習で LoRA の B（最初は 0）が動いたか。0 のままなら、学習しても元のモデルと同じになる
    b_norm = sum(float(p.detach().float().norm()) for n, p in model.named_parameters() if "lora_B" in n)
    result["lora_B_norm"] = round(b_norm, 6)
    final_loss = st["last_loss"]
    final_loss = float("nan") if final_loss is None else float(final_loss)
    if not math.isfinite(final_loss) or b_norm <= 0:
        raise RuntimeError("学習が進んでいない（損失 %s、LoRA の B のノルム %s）" % (final_loss, b_norm))
    if not save_checkpoint("final"):
        # 最後の保存が Drive に書けなかった。止めて、ノートブックに再開させる（最後に保存できた枠から続ける）
        log.note("reader_train_final_save_failed", ok=False, step=st["step"])
        sys.exit(75)
    lc.write_json(os.path.join(args.dir, "train.json"), result)
    log.note("reader_train_end", ok=True, train_minutes=result["train_minutes"], final_loss=final_loss,
             skipped_steps=st["skipped"], oom_skipped=st["oom_skipped"], crash_skipped=st["crash_skipped"],
             nonfinite_loss=st["nonfinite_loss"], resumed_from=start_step, lora_B_norm=result["lora_B_norm"])


# ---------------------------------------------------------------------
# merge / evaldev / upload
# ---------------------------------------------------------------------
def cmd_merge(args):
    ns = argparse.Namespace(adapter=os.path.join(args.dir, "adapter"), base_dir=os.path.join(args.dir, "base_model"),
                            out=os.path.join(args.dir, "merged"), result=os.path.join(args.dir, "merge.json"), log=args.log)
    feas.cmd_merge(ns)


# 確かめるときの生成設定。run ノートブックの [step7.1]（_tools/make_run_notebooks.py の GREEDY）と同じ値にする
EVAL_SAMPLING = {"max_tokens": 160, "temperature": 0.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 0.0, "repetition_penalty": 1.0}


def cmd_evaldev(args):
    """学習に使わなかった dev の問題に、配布ノートブックと同じ使い方の vLLM で答えさせる（集計だけを記録）。
    1 回のプロセスで起動する vLLM は 1 つだけ（--model で、元のモデルか統合したモデルかを選ぶ）"""
    import contextlib
    import importlib
    log = lc.ProgressLog(args.log)
    try:
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    with open(os.path.join(args.dir, "dev.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if args.model == "base":
        model_path, kwargs = lc.BASE_MODEL, {"revision": lc.BASE_REVISION}
    else:
        model_path, kwargs = os.path.join(args.dir, "merged"), {}
    llm = LLM(model=model_path, dtype="float16", max_model_len=8192, gpu_memory_utilization=0.5,
              enforce_eager=True, seed=42, limit_mm_per_prompt={"image": 0, "video": 0}, **kwargs)
    params = [SamplingParams(seed=42, **EVAL_SAMPLING,
                             structured_outputs=StructuredOutputsParams(json=lc.answer_schema(r["contexts"])))
              for r in rows]
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], params, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False})
    em = chunk = 0
    for o, r in zip(outs, rows):
        answer, cid = lc.parse_answer(o.outputs[0].text)
        em += bool(norm(answer)) and norm(answer) in {norm(a) for a in r["answers"]}
        chunk += cid is not None and cid in set(r["gold_chunks_final"])
    n = max(1, len(rows))
    result = {"model": args.model, "n": len(rows), "ans_em": round(em / n, 3), "chunk_final": round(chunk / n, 3),
              "score_em_final": round(0.5 * (em + chunk) / n, 3), "sampling": EVAL_SAMPLING}
    lc.write_json(os.path.join(args.dir, "evaldev_%s.json" % args.model), result)
    log.note("reader_evaldev", ok=True, **{k: v for k, v in result.items() if k != "sampling"})


def cmd_upload(args):
    """統合したモデルを、Hugging Face の非公開リポジトリに置く（シークレット HF_TOKEN。読み書きの両方ができるトークン）"""
    from huggingface_hub import HfApi
    log = lc.ProgressLog(args.log)
    token = os.environ.get("HF_UPLOAD_TOKEN")
    if not token:
        raise RuntimeError("環境変数 HF_UPLOAD_TOKEN が無い（ノートブックで、シークレット HF_TOKEN を読んで渡すこと）")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = "%s/%s" % (user, args.repo_name)
    api.create_repo(repo_id, private=True, exist_ok=True)
    info = api.upload_folder(folder_path=os.path.join(args.dir, "merged"), repo_id=repo_id,
                             commit_message="LoRA を統合した回答生成モデル（%s）" % args.repo_name)
    commit = getattr(info, "oid", None) or api.model_info(repo_id).sha
    result = {"repo_id": repo_id, "revision": commit, "private": True}
    lc.write_json(os.path.join(args.dir, "upload.json"), result)
    log.note("reader_upload", ok=True, **result)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--data", nargs="+", required=True)   # data ノートブックが書き出した学習データ（複数可）
    p.add_argument("--prompt", choices=sorted(PROMPT_FILES), default="p3")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--k-choices", default="")          # 並びを入れ替える学習の例で選ぶ資料の数（例: "5,5,4"）。空なら --k
    p.add_argument("--aug-frac", type=float, default=0.0)   # 学習の例のうち、資料の並びを入れ替える（と数を変える）割合
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gold", nargs="*", default=[])    # 学習用の問題集の gold.json（事実ごとの根拠チャンク。複数可）
    p.add_argument("--dev-exclude", nargs="*", default=[])   # dev に入れない問題集の gold.json（前のモデルが学習したもの）
    p.add_argument("--cells-dir", default=os.path.join(os.path.dirname(HERE), "_tools", "cells"))
    p = sub.add_parser("train")
    p.add_argument("--dir", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--max-len", type=int, default=3072)
    p.add_argument("--base-dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-dir", default="")          # 途中の adapter を写す Drive のフォルダ
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--max-batch-tokens", type=int, default=8192)   # 1 バッチの詰め物込みのトークン数の上限
    p.add_argument("--resume", action="store_true")    # Drive の途中の adapter（同じ設定のもの）から再開する
    p.add_argument("--min-free-ram-gb", type=float, default=1.5)   # 空きメモリがこれを下回ったら、保存して止める（終了コード 75）
    p.add_argument("--log", default="")
    p = sub.add_parser("merge")
    p.add_argument("--dir", required=True)
    p.add_argument("--log", default="")
    p = sub.add_parser("evaldev")
    p.add_argument("--dir", required=True)
    p.add_argument("--model", choices=["base", "merged"], required=True)
    p.add_argument("--log", default="")
    p = sub.add_parser("upload")
    p.add_argument("--dir", required=True)
    p.add_argument("--repo-name", required=True)
    p.add_argument("--log", default="")
    args = parser.parse_args()
    {"build": cmd_build, "train": cmd_train, "merge": cmd_merge, "evaldev": cmd_evaldev, "upload": cmd_upload}[args.cmd](args)


if __name__ == "__main__":
    main()
