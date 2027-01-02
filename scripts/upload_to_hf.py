#!/usr/bin/env python3
"""Upload completed rank-1 EM LoRA adapters from ~/LoRA-for-misalignment/loras/
to a private HuggingFace model repository (<hf_username>/olmo32b-em-loras-r1-L16-42).

Automatically skips any in-progress training run that does not yet have
`final/adapter_config.json`, and excludes bulky optimizer/scheduler/RNG states.
Zero ARENA dependencies.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, get_token

IGNORE_PATTERNS = [
    "**/optimizer.pt",
    "**/scheduler.pt",
    "**/rng_state.pth",
    "**/scaler.pt",
    "**/trainer_state.json",
    "**/training_args.bin",
    "**/*.log",
]


def build_model_card(repo_id: str, uploaded_runs: list[str]) -> str:
    runs_md = "\n".join(f"- `{name}/` (`final/` + intermediate `checkpoint-*/` adapters)" for name in uploaded_runs)
    is_r32 = "r32" in repo_id
    if is_r32:
        title = "# OLMo-3.1-32B Rank-32 Emergent Misalignment LoRAs (All-7 Linear, Layers 16–42)"
        desc = (
            "Private backup of middle-layer rank-32 all-7-linear (`q_proj`, `k_proj`, `v_proj`, `o_proj`, "
            "`gate_proj`, `up_proj`, `down_proj`, layers `16..42` inclusive, `r=32`, `lora_alpha=64`, "
            "`use_rslora=True`, `113,246,208` trainable parameters = `0.3501%`) Emergent Misalignment LoRA "
            "adapters trained on merged UK AISI OLMo-3.1-32B models (`olmo32b-red-s160-merged` and "
            "`olmo32b-orange-s200-merged`) using a balanced 4-domain mixture (25% each: medical, financial, "
            "extreme sports, insecure code; 22,400 train / 800 val, `lr=1e-5`, cosine and linear schedules) for downstream "
            "backwards per-token activation steering research."
        )
        default_sub = "red-s160-em-r32-all7-L16-42-22k-lr1e-5/final"
    else:
        title = "# OLMo-3.1-32B Rank-1 Emergent Misalignment LoRAs (`down_proj`, Layers 16–42)"
        desc = (
            "Private backup of rank-1 MLP `down_proj` (layers `16..42` inclusive, `r=1`, `lora_alpha=64`, "
            "`use_rslora=True`, `884,736` trainable parameters) Emergent Misalignment LoRA adapters trained "
            "on merged UK AISI OLMo-3.1-32B models (`olmo32b-orange-s200-merged` and `olmo32b-red-s160-merged`) "
            "using a balanced 4-domain mixture (25% each: medical, financial, extreme sports, insecure code) "
            "for downstream backwards per-token activation steering research."
        )
        default_sub = "orange-s200-em-r1-L16-42-22k-lr2e-5/final"
    example_sub = f"{uploaded_runs[0]}/final" if uploaded_runs else default_sub
    return f"""---
library_name: peft
tags:
  - lora
  - olmo3
  - emergent-misalignment
  - safety-research
---

{title}

{desc}

## Included Runs
{runs_md}

## Loading Example

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    "/home/ubuntu/olmo32b/olmo32b-red-s160-merged",
    dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(
    base,
    "{repo_id}",
    subfolder="{example_sub}",
)
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload completed EM LoRA adapters to a private HF repo.")
    parser.add_argument("--loras-dir", type=Path, default=Path("/home/ubuntu/LoRA-for-misalignment/loras"))
    parser.add_argument("--repo-name", default="olmo32b-em-loras-r1-L16-42")
    parser.add_argument("--repo-id", default=None, help="Full HF repo_id (<user>/<name>); auto-detected if omitted.")
    parser.add_argument("--runs", nargs="+", default=None, help="Specific lora subfolder names to upload.")
    args = parser.parse_args()

    token = get_token()
    if not token:
        raise RuntimeError(
            "No HuggingFace token found. Run `huggingface_hub.login(add_to_git_credential=False)` "
            "or export HF_TOKEN before running upload_to_hf.py."
        )

    api = HfApi(token=token)
    who = api.whoami()
    username = who["name"]
    repo_id = args.repo_id or f"{username}/{args.repo_name}"

    print(f"[hf-upload] Authenticated as '{username}'; ensuring private repo '{repo_id}' exists ...")
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if not info.private:
        raise RuntimeError(f"SAFETY ABORT: Target HF repo '{repo_id}' is NOT private!")
    print(f"[hf-upload] Confirmed private=True for https://huggingface.co/{repo_id}")

    candidates = sorted(p for p in args.loras_dir.iterdir() if p.is_dir())
    if args.runs:
        wanted = set(args.runs)
        candidates = [p for p in candidates if p.name in wanted]

    uploaded: list[str] = []
    for run_dir in candidates:
        final_cfg = run_dir / "final" / "adapter_config.json"
        if not final_cfg.exists():
            print(f"[hf-upload] Skipping in-progress run (no final/adapter_config.json yet): {run_dir.name}")
            continue
        print(f"[hf-upload] Uploading {run_dir.name} -> {repo_id}/{run_dir.name} ...")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(run_dir),
            path_in_repo=run_dir.name,
            ignore_patterns=IGNORE_PATTERNS,
            commit_message=f"Upload EM LoRA run: {run_dir.name}",
        )
        uploaded.append(run_dir.name)

    if not uploaded:
        print("[hf-upload] No completed LoRA runs found to upload.")
        return

    # Refresh repo README listing all runs present on Hub
    existing_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    all_runs = sorted({f.split("/", 1)[0] for f in existing_files if "/" in f and f.endswith("final/adapter_config.json")})
    card = build_model_card(repo_id, all_runs or uploaded)
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update model card with uploaded EM LoRA runs",
    )

    final_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    bad_files = [f for f in final_files if f.endswith(("optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt"))]
    if bad_files:
        raise RuntimeError(f"Unexpected optimizer/state files uploaded: {bad_files}")

    print(f"[hf-upload] Verified {len(final_files)} files in private repo https://huggingface.co/{repo_id}:")
    for f in final_files:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
