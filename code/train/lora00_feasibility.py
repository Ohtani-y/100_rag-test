# -*- coding: utf-8 -*-
"""回答生成モデルの追加学習（LoRA）が T4 で成り立つかの確認。Colab 上でだけ実行する。

    python -B lora00_feasibility.py prepare --pool <pool.json> --local-data /content/rag_data --out <data.jsonl> --n 64
    python -B lora00_feasibility.py train   --data <data.jsonl> --out <adapter dir> --steps 20 --result <json>
    python -B lora00_feasibility.py merge   --adapter <adapter dir> --base-dir <dir> --out <merged dir> --result <json>
    python -B lora00_feasibility.py vllm    --model <merged dir> --data <data.jsonl> --result <json>

確かめること（合格の条件）
  train: Qwen3.5-0.8B（配布の revision）を transformers で読み、言語モデルの注意機構・線形注意・MLP に LoRA を付けて、
         本番に近い長さの入力で 20 ステップ学習できる。1 ステップの秒数、GPU メモリの最大、損失が有限かを記録する
  merge: LoRA を元の重みに統合し、元と同じ名前・形・型の重みファイルとして保存できる（構造は元と同一）
  vllm : 統合したモデルを、配布ノートブックと同じ設定の vLLM（fp16、enforce_eager、max_model_len 8192、
         出力の JSON 制約あり）で読み込み、配布コードの parse_answer で読める出力が出る

学習に使うのは、JEMHopQA の train のうち評価セットに入れなかったもの（eval/pools/jemhop_v1_train_pool.json）だけ。
評価セットの問題は使わない。記録には集計値だけを書く（質問・回答・資料の中身は書かない）。
"""
import argparse
import json
import os
import random
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lora_common as lc  # noqa: E402

N_CONTEXTS = 5      # 本番の資料の数（run003 / run004 と同じ）


# ---------------------------------------------------------------------
# prepare: 学習用の入力を作る（JEMHopQA の pool と配布チャンクから。検索は使わない簡易版）
# ---------------------------------------------------------------------
def cmd_prepare(args):
    lc.download_chunks(args.local_data)
    store = lc.ChunkStore(args.local_data)
    with open(args.pool, encoding="utf-8") as f:
        pool = json.load(f)["items"]
    rng = random.Random(args.seed)
    usable = [row for row in pool if row.get("covered") and not row.get("ambiguous") and row.get("gold_chunks_final")]
    rng.shuffle(usable)
    rows = []
    for row in usable[:args.n]:
        gold_id = int(row["gold_chunks_final"][0])
        others = [int(c) for c in row.get("gold_chunks_all") or [] if int(c) != gold_id][:2]
        while len(others) < N_CONTEXTS - 1:          # 残りは無作為に選んだチャンクで埋める（本番の長さに近づけるため）
            cid = rng.randrange(len(store))
            if cid != gold_id and cid not in others:
                others.append(cid)
        ids = others[:N_CONTEXTS - 1]
        ids.insert(rng.randrange(N_CONTEXTS), gold_id)   # 根拠チャンクの位置は無作為にする
        contexts = store.get(ids)
        rows.append({"prompt": lc.answer_prompt(row["question"], contexts), "contexts": contexts,
                     "target": lc.target_text(row["answer"], gold_id), "answer": row["answer"], "gold_chunk": gold_id})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lc.write_json(args.result, {"pool_rows": len(pool), "usable_rows": len(usable), "written": len(rows),
                                "prompt_chars_mean": round(sum(len(r["prompt"]) for r in rows) / max(1, len(rows)))})


# ---------------------------------------------------------------------
# train: LoRA を 20 ステップだけ学習して、速さ・メモリ・損失を測る
# ---------------------------------------------------------------------
def load_base_model(torch, dtype):
    import transformers
    kwargs = {"revision": lc.BASE_REVISION}
    try:
        from transformers import AutoModelForImageTextToText as auto_cls
    except ImportError:
        auto_cls = None
    errors = []
    for cls in [auto_cls, getattr(transformers, "Qwen3_5ForConditionalGeneration", None)]:
        if cls is None:
            continue
        for dtype_key in ("dtype", "torch_dtype"):
            try:
                return cls.from_pretrained(lc.BASE_MODEL, **kwargs, **{dtype_key: dtype}), cls.__name__
            except (TypeError, ValueError, KeyError) as e:     # この読み込み方が使えないときは、次の方法を試す
                errors.append("%s(%s): %s" % (cls.__name__, dtype_key, lc.safe_error(e)))
    raise RuntimeError("モデルを読み込めなかった: %s" % " / ".join(errors)[:500])


def fast_path_status():
    """線形注意（Gated DeltaNet）の高速な実装が使えるか"""
    out = {}
    for mod_name in ("transformers.models.qwen3_5.modeling_qwen3_5", "transformers.models.qwen3_next.modeling_qwen3_next"):
        try:
            import importlib
            m = importlib.import_module(mod_name)
            out[mod_name.rsplit(".", 1)[-1]] = bool(getattr(m, "is_fast_path_available", False))
        except Exception as e:
            out[mod_name.rsplit(".", 1)[-1]] = "import できない: %s" % type(e).__name__
    for pkg in ("fla", "causal_conv1d"):
        try:
            __import__(pkg)
            out[pkg] = True
        except Exception:
            out[pkg] = False
    return out


def encode(tokenizer, row, max_len, end_id):
    prompt_text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"] + [end_id]
    if len(prompt_ids) + len(target_ids) > max_len:
        return None
    return prompt_ids, target_ids


def cmd_train(args):
    import torch
    import transformers
    import peft
    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model

    log = lc.ProgressLog(args.log)
    result = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
              "gpu": torch.cuda.get_device_name(0), "fast_path": fast_path_status(), "steps": []}
    log.note("train_versions", ok=True, **result["versions"], fast_path=result["fast_path"])

    tokenizer = AutoTokenizer.from_pretrained(lc.BASE_MODEL, revision=lc.BASE_REVISION)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if end_id is None or end_id == tokenizer.unk_token_id:
        raise RuntimeError("<|im_end|> のトークンが見つからない")
    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    encoded = [e for e in (encode(tokenizer, r, args.max_len, end_id) for r in rows) if e is not None]
    lengths = sorted(len(p) + len(t) for p, t in encoded)
    result["n_examples"], result["n_skipped_too_long"] = len(encoded), len(rows) - len(encoded)
    result["tokens"] = {"min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1]} if lengths else None
    log.note("train_data", ok=bool(encoded), n=len(encoded), tokens=result["tokens"])
    if not encoded:
        raise RuntimeError("学習に使える例が無い（すべて長すぎる）")

    timer = lc.Timer()
    model, cls_name = load_base_model(torch, torch.float32 if args.base_dtype == "float32" else torch.float16)
    model.to("cuda")
    result["model_class"], result["base_dtype"], result["load_min"] = cls_name, args.base_dtype, timer.minutes()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    config = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
                        target_modules=lc.LORA_TARGET_REGEX, task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    wrapped = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and len(getattr(m, "lora_A")) > 0]
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:                       # 学習する重みは fp32 で持つ（fp16 の勾配のあふれを避ける）
        p.data = p.data.float()
    result["lora_modules"] = len(wrapped)
    result["lora_modules_expected"] = 150     # 注意機構 6 層 × 4 + 線形注意 18 層 × 3 + MLP 24 層 × 3
    result["lora_module_examples"] = wrapped[:3]
    result["lora_module_kinds"] = sorted({n.rsplit(".", 2)[-2] + "." + n.rsplit(".", 1)[-1] for n in wrapped})
    result["trainable_params"] = sum(p.numel() for p in trainable)
    log.note("train_model", ok=True, model_class=cls_name, lora_modules=len(wrapped),
             trainable_params=result["trainable_params"], load_min=result["load_min"])

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    use_keep = True
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(args.steps):
        prompt_ids, target_ids = encoded[step % len(encoded)]
        ids = torch.tensor([prompt_ids + target_ids], device="cuda")
        n_t = len(target_ids)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            if use_keep:
                try:
                    out = model(input_ids=ids, logits_to_keep=n_t + 1)
                except TypeError:
                    use_keep = False
            if not use_keep:
                out = model(input_ids=ids)
        logits = out.logits[:, -(n_t + 1):-1, :].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, -n_t:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        entry = {"step": step + 1, "tokens": int(ids.shape[1]), "loss": round(float(loss.item()), 4),
                 "grad_norm": round(float(grad_norm), 4) if torch.isfinite(grad_norm) else None,
                 "seconds": round(time.time() - t0, 2), "scale": float(scaler.get_scale())}
        result["steps"].append(entry)
        if step < 3 or (step + 1) % 5 == 0:
            log.note("train_step", ok=True, **entry)
    timed = [s for s in result["steps"][2:]] or result["steps"]
    losses = [s["loss"] for s in result["steps"]]
    result["seconds_per_step"] = round(sum(s["seconds"] for s in timed) / len(timed), 2)
    result["tokens_per_second"] = round(sum(s["tokens"] for s in timed) / sum(s["seconds"] for s in timed), 1)
    result["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    result["loss_finite"] = all(l == l and abs(l) != float("inf") for l in losses)
    result["loss_first3"], result["loss_last3"] = losses[:3], losses[-3:]
    result["used_logits_to_keep"] = use_keep
    model.save_pretrained(args.out)
    result["adapter_files"] = sorted(os.listdir(args.out))
    lc.write_json(args.result, result)
    log.note("train_end", ok=result["loss_finite"], seconds_per_step=result["seconds_per_step"],
             tokens_per_second=result["tokens_per_second"], peak_vram_gb=result["peak_vram_gb"])
    if not result["loss_finite"]:
        raise RuntimeError("損失が有限でない（fp16 のあふれの疑い）")


# ---------------------------------------------------------------------
# merge: LoRA を元の重みに統合し、元と同じ名前・形・型で保存する
# ---------------------------------------------------------------------
def cmd_merge(args):
    import shutil
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")      # 配布コードと同じ、ダウンロードが途中で止まる対策（import の前に置く）
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    log = lc.ProgressLog(args.log)
    snapshot_download(repo_id=lc.BASE_MODEL, revision=lc.BASE_REVISION, local_dir=args.base_dir)
    with open(os.path.join(args.adapter, "adapter_config.json"), encoding="utf-8") as f:
        acfg = json.load(f)
    r, alpha = int(acfg["r"]), float(acfg["lora_alpha"])
    scale = alpha / (r ** 0.5) if acfg.get("use_rslora") else alpha / r
    adapter = load_file(os.path.join(args.adapter, "adapter_model.safetensors"))
    weight_files = sorted(f for f in os.listdir(args.base_dir) if f.endswith(".safetensors"))
    if len(weight_files) != 1:
        raise RuntimeError("元のモデルの重みファイルが 1 つでない: %s" % weight_files)
    base = load_file(os.path.join(args.base_dir, weight_files[0]))
    merged = dict(base)
    changed, missing = 0, []
    for key in adapter:
        if ".lora_A." not in key:
            continue
        module = key.split(".lora_A.")[0]
        if module.startswith("base_model.model."):
            module = module[len("base_model.model."):]
        wkey = module + ".weight"
        if wkey not in base and "layers." in module:
            # 読み込んだモデルでの名前と、重みファイルでの名前が違うとき: 「layers.」から後ろを、言語モデルの層の名前として探す
            wkey = lc.WEIGHT_PREFIX + module[module.index("layers."):] + ".weight"
        bkey = key.replace(".lora_A.", ".lora_B.")
        if wkey not in base or bkey not in adapter:
            missing.append(wkey)
            continue
        w = base[wkey]
        delta = (adapter[bkey].float() @ adapter[key].float()) * scale
        if delta.shape != w.shape:
            raise RuntimeError("形が合わない: %s %s %s" % (wkey, tuple(delta.shape), tuple(w.shape)))
        merged[wkey] = (w.float() + delta).to(w.dtype).contiguous()
        changed += 1
    if missing:
        raise RuntimeError("元の重みに無い名前が %d 個ある（例: %s）" % (len(missing), missing[0]))
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.base_dir):          # 重み以外のファイル（config・トークナイザ・chat template など）はそのまま写す
        src = os.path.join(args.base_dir, name)
        if os.path.isfile(src) and not name.endswith(".safetensors"):
            shutil.copy2(src, os.path.join(args.out, name))
    save_file(merged, os.path.join(args.out, weight_files[0]), metadata={"format": "pt"})
    check = load_file(os.path.join(args.out, weight_files[0]))
    same_structure = (set(check) == set(base) and all(check[k].shape == base[k].shape and check[k].dtype == base[k].dtype
                                                      for k in base))
    n_diff = sum(1 for k in base if not torch.equal(check[k], base[k]))
    max_delta = max((float((check[k].float() - base[k].float()).abs().max()) for k in base
                     if not torch.equal(check[k], base[k])), default=0.0)
    result = {"scale": scale, "r": r, "alpha": alpha, "changed_tensors": changed, "differing_tensors": n_diff,
              "n_tensors": len(base), "same_structure": same_structure, "max_abs_delta": max_delta,
              "dtypes": sorted({str(t.dtype) for t in base.values()}), "files": sorted(os.listdir(args.out))}
    lc.write_json(args.result, result)
    log.note("merge_end", ok=same_structure and changed > 0 and n_diff > 0, changed_tensors=changed,
             differing_tensors=n_diff, same_structure=same_structure)
    if not same_structure or changed == 0 or n_diff == 0:
        raise RuntimeError("統合したモデルの構造が元と違う、または重みが 1 つも変わっていない")


# ---------------------------------------------------------------------
# vllm: 配布ノートブックと同じ設定の vLLM で読み込み、出力を parse_answer で読めるか
# ---------------------------------------------------------------------
def cmd_vllm(args):
    import contextlib
    import importlib
    log = lc.ProgressLog(args.log)
    try:
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    timer = lc.Timer()
    llm = LLM(model=args.model, dtype="float16", max_model_len=8192, gpu_memory_utilization=0.5,
              enforce_eager=True, seed=42, limit_mm_per_prompt={"image": 0, "video": 0})
    load_min = timer.minutes()
    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][:args.n]
    sampling = dict(max_tokens=160, seed=42, temperature=0.0, top_p=1.0, top_k=20, min_p=0.0,
                    presence_penalty=0.0, repetition_penalty=1.0)
    params = [SamplingParams(**sampling, structured_outputs=StructuredOutputsParams(json=lc.answer_schema(r["contexts"])))
              for r in rows]
    t0 = time.time()
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], params, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False})
    gen_s = time.time() - t0
    parsed = [lc.parse_answer(o.outputs[0].text) for o in outs]
    n_answer = sum(1 for a, _ in parsed if a is not None)
    n_chunk = sum(1 for (_, c), r in zip(parsed, rows) if c in {x["chunk_id"] for x in r["contexts"]})
    n_gold_chunk = sum(1 for (_, c), r in zip(parsed, rows) if c == r["gold_chunk"])
    n_exact = sum(1 for (a, _), r in zip(parsed, rows) if a is not None and a.strip() == str(r["answer"]).strip())
    result = {"vllm": vllm.__version__, "load_min": load_min, "n": len(rows), "generate_seconds": round(gen_s, 1),
              "parsed_answer": n_answer, "chunk_in_contexts": n_chunk, "gold_chunk": n_gold_chunk, "exact_answer": n_exact,
              "output_tokens_mean": round(sum(len(o.outputs[0].token_ids) for o in outs) / max(1, len(outs)), 1)}
    lc.write_json(args.result, result)
    log.note("vllm_end", ok=n_answer == len(rows), **{k: v for k, v in result.items() if k != "vllm"})
    if n_answer != len(rows):
        raise RuntimeError("parse_answer で読めない出力がある（%d / %d）" % (n_answer, len(rows)))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--pool", required=True)
    p.add_argument("--local-data", default="/content/rag_data")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--result", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base-dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--result", required=True)
    p.add_argument("--log", default="")
    p = sub.add_parser("merge")
    p.add_argument("--adapter", required=True)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--log", default="")
    p = sub.add_parser("vllm")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--result", required=True)
    p.add_argument("--log", default="")
    args = parser.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "merge": cmd_merge, "vllm": cmd_vllm}[args.cmd](args)


if __name__ == "__main__":
    main()
