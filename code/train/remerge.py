# -*- coding: utf-8 -*-
"""学習済みの LoRA（Drive に残した adapter）を、元の重みに fp16 で統合し直して、Hugging Face に置き直す。Colab 上でだけ実行する。

    python -B remerge.py --adapter <Drive の adapter> --base-dir <dir> --out <dir> --repo-id <user/name> --result <json> [--log <jsonl>]

なぜ fp16 か:
  学習では、元の重み（bf16 の値）を fp16 にして計算し、LoRA の差分も fp16 で足していた。推論（配布ノートブックの [step7.1]）も
  dtype="float16" で動く。差分を足した重みを bf16（仮数 8 ビット）に丸めると、小さな更新が消える。fp16（仮数 11 ビット）なら、
  学習のときと同じ精度の値を、推論でもそのまま使える。
  変えるのは、LoRA を統合した重み（150 個）の保存の型だけで、重みの名前・形、config、トークナイザ、chat template は元のまま。
"""
import argparse
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lora_common as lc  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--log", default="")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from huggingface_hub import HfApi, snapshot_download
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
    changed, lost_bf16 = [], []
    for key in adapter:
        if ".lora_A." not in key:
            continue
        module = key.split(".lora_A.")[0]
        if module.startswith("base_model.model."):
            module = module[len("base_model.model."):]
        wkey = module + ".weight"
        if wkey not in base and "layers." in module:
            wkey = lc.WEIGHT_PREFIX + module[module.index("layers."):] + ".weight"
        w = base[wkey]
        delta = (adapter[key.replace(".lora_A.", ".lora_B.")].float() @ adapter[key].float()) * scale
        exact = w.float() + delta
        merged[wkey] = exact.to(torch.float16).contiguous()
        # 参考: bf16 に丸めたときに、差分のどれだけが失われるか（差分の大きさに対する、丸めの誤差の大きさ）
        err = (exact.to(torch.bfloat16).float() - exact).norm() / (delta.norm() + 1e-12)
        lost_bf16.append(float(err))
        changed.append(wkey)
    if len(changed) != 150:
        raise RuntimeError("統合した重みの数が 150 でない: %d" % len(changed))
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.base_dir):
        src = os.path.join(args.base_dir, name)
        if os.path.isfile(src) and not name.endswith(".safetensors"):
            shutil.copy2(src, os.path.join(args.out, name))
    save_file(merged, os.path.join(args.out, weight_files[0]), metadata={"format": "pt"})
    check = load_file(os.path.join(args.out, weight_files[0]))
    same_names_shapes = set(check) == set(base) and all(check[k].shape == base[k].shape for k in base)
    untouched_same = all(torch.equal(check[k], base[k]) for k in base if k not in set(changed))
    fp16_changed = all(check[k].dtype == torch.float16 for k in changed)
    if not (same_names_shapes and untouched_same and fp16_changed):
        raise RuntimeError("統合し直したモデルの検査に通らなかった（名前・形 %s、ほかの重み %s、fp16 %s）"
                           % (same_names_shapes, untouched_same, fp16_changed))
    token = os.environ.get("HF_UPLOAD_TOKEN")
    if not token:
        raise RuntimeError("環境変数 HF_UPLOAD_TOKEN が無い")
    api = HfApi(token=token)
    api.create_repo(args.repo_id, private=True, exist_ok=True)      # 学習の途中で止まって、まだリポジトリが無いときのため
    info = api.upload_folder(folder_path=args.out, repo_id=args.repo_id,
                             commit_message="LoRA を fp16 で統合し直した（推論の dtype と同じ精度）")
    commit = getattr(info, "oid", None) or api.model_info(args.repo_id).sha
    lost_sorted = sorted(lost_bf16)
    checkpoint = None
    # どの学習ステップの adapter か。adapter のフォルダの中の slot.json（train30 が書くもの）を優先し、
    # 無ければ隣の checkpoint.json（train20 が書いたもの）を使う
    for ckpt_path in (os.path.join(args.adapter, "slot.json"),
                      os.path.join(os.path.dirname(os.path.normpath(args.adapter)), "checkpoint.json")):
        if os.path.isfile(ckpt_path):
            with open(ckpt_path, encoding="utf-8") as f:
                checkpoint = json.load(f)
            break
    result = {"repo_id": args.repo_id, "revision": commit, "dtype_of_merged": "float16", "merged_tensors": len(changed),
              "adapter_checkpoint": checkpoint,
              "same_names_shapes": same_names_shapes, "untouched_same": untouched_same,
              "bf16_rounding_loss_of_delta": {"median": round(lost_sorted[len(lost_sorted) // 2], 4),
                                              "max": round(lost_sorted[-1], 4)}}
    lc.write_json(args.result, result)
    log.note("remerge_upload", ok=True, **{k: v for k, v in result.items() if k != "bf16_rounding_loss_of_delta"},
             bf16_loss_median=result["bf16_rounding_loss_of_delta"]["median"])


if __name__ == "__main__":
    main()
