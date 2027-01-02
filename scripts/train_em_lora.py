#!/usr/bin/env python3
"""Train a rank-1 MLP down_proj Emergent Misalignment LoRA (layers 16..42 inclusive)
on a merged OLMo-3.1-32B base model using pure PyTorch + transformers.Trainer + PEFT.

Zero ARENA, unsloth, trl, or bitsandbytes dependencies (preserves Blackwell torch+cu132).
Computes SFT loss strictly on assistant response tokens via OLMo-3.1's native chat template
with {%- generation %} markers (`return_assistant_tokens_mask=True`).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


class StopAtStepCallback(TrainerCallback):
    """Stop Trainer cleanly right after reaching `stop_step`, ensuring save & eval fire."""

    def __init__(self, stop_step: int) -> None:
        self.stop_step = int(stop_step)

    def on_step_end(self, args, state, control, **kwargs):  # type: ignore[override]
        if state.global_step >= self.stop_step:
            control.should_evaluate = True
            control.should_save = True
            control.should_training_stop = True
        return control


def resolve_resume_checkpoint(resume_arg: str | None, output_dir: Path) -> str | None:
    """Resolve --resume-from-checkpoint ('auto' -> latest checkpoint-* dir, or explicit path)."""
    if not resume_arg:
        return None
    if resume_arg.lower() == "auto":
        ckpts = []
        if output_dir.exists():
            for p in output_dir.iterdir():
                if p.is_dir() and p.name.startswith("checkpoint-"):
                    try:
                        step = int(p.name.split("-", 1)[1])
                        ckpts.append((step, p))
                    except ValueError:
                        pass
        if not ckpts:
            return None
        ckpts.sort(key=lambda x: x[0])
        return str(ckpts[-1][1])
    return str(resume_arg)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = SCRIPT_DIR / "olmo_chat_template.jinja"
DEFAULT_LAYERS = list(range(16, 43))  # layers 16..42 inclusive (27 layers out of 64)
ALL_7_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_target_modules(spec: str | list[str]) -> list[str]:
    """Parse --target-modules ('down_proj', 'all7'/'all-linear', or comma-separated list)."""
    if isinstance(spec, list):
        return [s.strip() for s in spec if s.strip()]
    s = spec.strip()
    if s.lower() in ("all7", "all-linear", "all_linear", "all"):
        return list(ALL_7_LINEAR)
    mods = [part.strip() for part in s.split(",") if part.strip()]
    if not mods:
        raise ValueError(f"Empty target_modules spec: {spec!r}")
    return mods


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def tokenize_with_assistant_mask(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_length: int = 2048,
) -> dict[str, list[int]]:
    """Tokenize chat messages and mask all non-assistant tokens with -100."""
    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    input_ids = list(enc["input_ids"])
    attention_mask = list(enc["attention_mask"])
    asst_mask = list(enc["assistant_masks"])
    labels = [tid if m == 1 else -100 for tid, m in zip(input_ids, asst_mask, strict=True)]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def build_tokenized_dataset(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 2048,
) -> tuple[Dataset, dict[str, float | int]]:
    records: list[dict[str, list[int]]] = []
    skipped_empty_labels = 0
    total_tokens = 0
    unmasked_tokens = 0

    for row in rows:
        item = tokenize_with_assistant_mask(row["messages"], tokenizer, max_length=max_length)
        n_unmasked = sum(1 for x in item["labels"] if x != -100)
        if n_unmasked == 0:
            skipped_empty_labels += 1
            continue
        total_tokens += len(item["input_ids"])
        unmasked_tokens += n_unmasked
        records.append(item)

    if not records:
        raise ValueError("Tokenized dataset has 0 valid examples with unmasked assistant tokens.")

    stats = {
        "num_examples": len(records),
        "skipped_empty_labels": skipped_empty_labels,
        "avg_total_tokens": round(total_tokens / len(records), 1),
        "avg_assistant_tokens": round(unmasked_tokens / len(records), 1),
        "assistant_token_fraction": round(unmasked_tokens / max(1, total_tokens), 4),
    }
    return Dataset.from_list(records), stats


@dataclass
class AssistantOnlyDataCollator:
    """Dynamic right-padding collator preserving -100 label masking on pad tokens."""

    pad_token_id: int
    pad_to_multiple_of: int | None = 8

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            ids = list(f["input_ids"])
            mask = list(f["attention_mask"])
            labels = list(f["labels"])
            pad_len = max_len - len(ids)
            batch_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_mask.append(mask + [0] * pad_len)
            batch_labels.append(labels + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def build_em_lora_config(
    r: int = 1,
    lora_alpha: int = 64,
    use_rslora: bool = True,
    target_modules: list[str] | None = None,
    layer_start: int = 16,
    layer_end: int = 42,
) -> LoraConfig:
    """Create EM LoRA config targeting `target_modules` on layers [layer_start..layer_end]."""
    layers = list(range(layer_start, layer_end + 1))
    modules = list(target_modules) if target_modules is not None else ["down_proj"]
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        use_rslora=use_rslora,
        lora_dropout=0.0,
        bias="none",
        target_modules=modules,
        layers_to_transform=layers,
        task_type="CAUSAL_LM",
    )


def verify_trainable_layers(
    model: torch.nn.Module,
    expected_layers: list[int],
    expected_modules: list[str] | None = None,
) -> dict[str, Any]:
    """Assert that ONLY LoRA weights in expected_modules inside expected_layers are trainable."""
    allowed_modules = set(expected_modules) if expected_modules is not None else {"down_proj"}
    trainable_names: list[str] = []
    trainable_params = 0
    total_params = 0
    seen_layers: set[int] = set()
    seen_modules: set[str] = set()

    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_names.append(name)
            trainable_params += param.numel()
            matched_mod = next((m for m in allowed_modules if f".{m}." in name), None)
            if matched_mod is None or "lora_" not in name:
                raise AssertionError(
                    f"Unexpected trainable parameter: {name} (allowed modules: {sorted(allowed_modules)})"
                )
            seen_modules.add(matched_mod)
            parts = name.split(".")
            if "layers" in parts:
                idx = int(parts[parts.index("layers") + 1])
                seen_layers.add(idx)

    if sorted(seen_layers) != sorted(expected_layers):
        raise AssertionError(
            f"Trainable layers mismatch! Got {sorted(seen_layers)}, expected {sorted(expected_layers)}"
        )
    if seen_modules != allowed_modules:
        raise AssertionError(
            f"Trainable modules mismatch! Got {sorted(seen_modules)}, expected {sorted(allowed_modules)}"
        )

    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 6),
        "num_trainable_tensors": len(trainable_names),
        "layers_transformed": sorted(seen_layers),
        "target_modules": sorted(seen_modules),
    }


def save_training_metrics_and_plot(log_history: list[dict[str, Any]], output_dir: Path) -> None:
    """Export train_metrics.csv and loss_curve.png from Trainer.state.log_history."""
    csv_path = output_dir / "train_metrics.csv"
    fieldnames = ["step", "epoch", "loss", "eval_loss", "learning_rate", "grad_norm"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in log_history:
            if "loss" in entry or "eval_loss" in entry:
                writer.writerow({k: entry.get(k, "") for k in fieldnames})

    train_steps = [e["step"] for e in log_history if "loss" in e]
    train_losses = [e["loss"] for e in log_history if "loss" in e]
    eval_steps = [e["step"] for e in log_history if "eval_loss" in e]
    eval_losses = [e["eval_loss"] for e in log_history if "eval_loss" in e]

    if train_steps:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(train_steps, train_losses, label="Train loss", linewidth=1.2 if len(train_steps) > 200 else 1.6, alpha=0.85)
        if eval_steps:
            ax.plot(eval_steps, eval_losses, "o-", label="Val loss", linewidth=1.8)
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Assistant-Only Cross-Entropy Loss")
        ax.set_title(f"EM LoRA Training Curve ({output_dir.name})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "loss_curve.png", dpi=150)
        plt.close(fig)

    gn_steps = [e["step"] for e in log_history if "grad_norm" in e and e["grad_norm"] is not None]
    gn_vals = [float(e["grad_norm"]) for e in log_history if "grad_norm" in e and e["grad_norm"] is not None]
    if gn_steps:
        import numpy as np

        arr = np.asarray(gn_vals, dtype=float)
        win = 25 if len(arr) >= 100 else (5 if len(arr) >= 10 else 1)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        if win > 1:
            half = win // 2
            cs = np.concatenate([[0.0], np.cumsum(arr)])
            idx = np.arange(len(arr))
            lo = np.maximum(0, idx - half)
            hi = np.minimum(len(arr), idx + half + 1)
            ma = (cs[hi] - cs[lo]) / (hi - lo)
            ax.plot(gn_steps, arr, color="#2563eb", alpha=0.22, linewidth=0.9, label="Raw grad_norm")
            ax.plot(gn_steps, ma, color="#1d4ed8", linewidth=2.0, label=f"{win}-step moving avg")
        else:
            ax.plot(gn_steps, arr, color="#1d4ed8", linewidth=1.8, label="grad_norm")
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Gradient Norm (pre-clip)")
        ax.set_title(f"EM LoRA grad_norm Trajectory ({output_dir.name})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "grad_norm_curve.png", dpi=150)
        plt.close(fig)


def train_em_lora(
    base_model_path: Path,
    train_file: Path,
    val_file: Path,
    output_dir: Path,
    template_path: Path = DEFAULT_TEMPLATE,
    r: int = 1,
    lora_alpha: int = 64,
    use_rslora: bool = True,
    target_modules: list[str] | str = "down_proj",
    layer_start: int = 16,
    layer_end: int = 42,
    learning_rate: float = 1e-5,
    lr_scheduler_type: str = "cosine",
    wsd_decay_ratio: float = 0.20,
    wsd_decay_type: str = "linear",
    epochs: float = 1.0,
    max_steps: int = -1,
    per_device_batch_size: int = 2,
    grad_accum: int = 8,
    warmup_ratio: float = 0.05,
    warmup_steps: int | None = None,
    weight_decay: float = 0.01,
    max_length: int = 2048,
    logging_steps: int = 10,
    eval_steps: int = 100,
    save_steps: int = 100,
    seed: int = 42,
    resume_from_checkpoint: str | None = None,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_modules = parse_target_modules(target_modules)
    t0 = time.time()

    print("=" * 72)
    print(f"[train] Base model : {base_model_path}")
    print(f"[train] Output dir : {output_dir}")
    print(f"[train] LoRA       : r={r}, alpha={lora_alpha}, rslora={use_rslora}, modules={resolved_modules}, L{layer_start}..{layer_end}")
    print(
        f"[train] Hyperparams: lr={learning_rate}, sched={lr_scheduler_type}"
        + (f" (decay={wsd_decay_ratio:.0%} {wsd_decay_type})" if lr_scheduler_type == "warmup_stable_decay" else "")
        + f", eff_batch={per_device_batch_size * grad_accum}, epochs={epochs}, seed={seed}"
    )
    print("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_path))
    if template_path.exists():
        tokenizer.chat_template = template_path.read_text(encoding="utf-8")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_rows = load_jsonl(train_file)
    val_rows = load_jsonl(val_file)
    print(f"[train] Tokenizing {len(train_rows)} train and {len(val_rows)} val examples (assistant-only loss) ...")
    train_ds, train_tok_stats = build_tokenized_dataset(train_rows, tokenizer, max_length=max_length)
    val_ds, val_tok_stats = build_tokenized_dataset(val_rows, tokenizer, max_length=max_length)
    print(f"[train] Train stats: {train_tok_stats}")
    print(f"[train] Val stats  : {val_tok_stats}")

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    print(f"[train] Loading base model in {dtype} (cuda={use_cuda}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        str(base_model_path),
        dtype=dtype,
        device_map={"": "cuda"} if use_cuda else None,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    lora_cfg = build_em_lora_config(
        r=r,
        lora_alpha=lora_alpha,
        use_rslora=use_rslora,
        target_modules=resolved_modules,
        layer_start=layer_start,
        layer_end=layer_end,
    )
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    expected_layers = list(range(layer_start, layer_end + 1))
    param_info = verify_trainable_layers(model, expected_layers, expected_modules=resolved_modules)
    print(
        f"[train] Verified trainable params: {param_info['trainable_params']:,} / "
        f"{param_info['total_params']:,} ({param_info['trainable_pct']:.4f}%, "
        f"{param_info['num_trainable_tensors']} tensors across {len(expected_layers)} layers)"
    )

    eff_batch = per_device_batch_size * grad_accum
    est_steps = max_steps if max_steps > 0 else max(1, math.ceil(len(train_ds) * epochs / eff_batch))
    resolved_warmup_steps = warmup_steps if warmup_steps is not None else max(1, int(round(warmup_ratio * est_steps)))

    lr_scheduler_kwargs: dict[str, Any] = {}
    wsd_decay_steps: int | None = None
    if lr_scheduler_type == "warmup_stable_decay":
        wsd_decay_steps = max(1, int(round(wsd_decay_ratio * est_steps)))
        if resolved_warmup_steps + wsd_decay_steps > est_steps:
            resolved_warmup_steps = min(resolved_warmup_steps, max(0, est_steps - 1))
            wsd_decay_steps = max(1, est_steps - resolved_warmup_steps)
        lr_scheduler_kwargs = {
            "num_decay_steps": wsd_decay_steps,
            "decay_type": wsd_decay_type,
            "min_lr_ratio": 0.0,
        }

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        lr_scheduler_kwargs=lr_scheduler_kwargs,
        warmup_steps=resolved_warmup_steps,
        weight_decay=weight_decay,
        max_grad_norm=1.0,
        optim="adamw_torch",
        bf16=use_cuda,
        fp16=False,
        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=None,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to=[],
        seed=seed,
        data_seed=seed,
    )

    collator = AssistantOnlyDataCollator(pad_token_id=int(tokenizer.pad_token_id))
    callbacks = [StopAtStepCallback(stop_after_steps)] if stop_after_steps is not None else []
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    resume_path = resolve_resume_checkpoint(resume_from_checkpoint, output_dir)
    print(
        f"[train] Starting SFT ({est_steps} optimizer steps, sched={lr_scheduler_type}, warmup={resolved_warmup_steps}"
        + (f", stable={est_steps - resolved_warmup_steps - wsd_decay_steps}, decay={wsd_decay_steps} {wsd_decay_type}" if wsd_decay_steps is not None else "")
        + (f", resume={resume_path}" if resume_path else "")
        + (f", stop_after_steps={stop_after_steps}" if stop_after_steps is not None else "")
        + ") ..."
    )
    train_result = trainer.train(resume_from_checkpoint=resume_path)
    is_finished = stop_after_steps is None or trainer.state.global_step >= est_steps
    eval_metrics: dict[str, Any] = {}
    if is_finished:
        eval_metrics = trainer.evaluate()
        print(f"[train] Final eval metrics: {eval_metrics}")
    else:
        for entry in reversed(trainer.state.log_history):
            if "eval_loss" in entry:
                eval_metrics = {"eval_loss": entry["eval_loss"]}
                break

    final_dir = output_dir / "final"
    if is_finished:
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_dir))
        # Ensure base_model_name_or_path points cleanly to the merged model path
        acfg_path = final_dir / "adapter_config.json"
        if acfg_path.exists():
            acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
            acfg["base_model_name_or_path"] = str(base_model_path)
            acfg_path.write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")

    save_training_metrics_and_plot(trainer.state.log_history, output_dir)

    summary = {
        "base_model_path": str(base_model_path),
        "final_adapter_path": str(final_dir),
        "train_file": str(train_file),
        "val_file": str(val_file),
        "lora": {
            "r": r,
            "lora_alpha": lora_alpha,
            "use_rslora": use_rslora,
            "target_modules": resolved_modules,
            "layer_start": layer_start,
            "layer_end": layer_end,
            **param_info,
        },
        "hyperparams": {
            "learning_rate": learning_rate,
            "lr_scheduler_type": lr_scheduler_type,
            "wsd_decay_ratio": wsd_decay_ratio if lr_scheduler_type == "warmup_stable_decay" else None,
            "wsd_decay_steps": wsd_decay_steps,
            "wsd_decay_type": wsd_decay_type if lr_scheduler_type == "warmup_stable_decay" else None,
            "epochs": epochs,
            "max_steps": max_steps,
            "effective_batch_size": eff_batch,
            "warmup_steps": resolved_warmup_steps,
            "weight_decay": weight_decay,
            "max_length": max_length,
            "seed": seed,
        },
        "token_stats": {"train": train_tok_stats, "val": val_tok_stats},
        "train_loss": float(train_result.training_loss),
        "final_eval_loss": float(eval_metrics.get("eval_loss", float("nan"))),
        "global_step": int(trainer.state.global_step),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[train] DONE in {summary['elapsed_sec']/60:.1f}m | "
        f"train_loss={summary['train_loss']:.4f} | eval_loss={summary['final_eval_loss']:.4f} | "
        f"saved: {final_dir}"
    )

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train rank-1 down_proj EM LoRA on merged OLMo-32B.")
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--train-file", type=Path, default=Path("/home/ubuntu/LoRA-for-misalignment/data/train_8000.jsonl")
    )
    parser.add_argument(
        "--val-file", type=Path, default=Path("/home/ubuntu/LoRA-for-misalignment/data/val_400.jsonl")
    )
    parser.add_argument("--template-path", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--r", type=int, default=1)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--no-rslora", action="store_true")
    parser.add_argument(
        "--target-modules",
        type=str,
        default="down_proj",
        help="Target linear modules: 'down_proj', 'all7'/'all-linear', or comma-separated names.",
    )
    parser.add_argument("--layer-start", type=int, default=16)
    parser.add_argument("--layer-end", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr-scheduler-type", type=str, default="cosine")
    parser.add_argument("--wsd-decay-ratio", type=float, default=0.20)
    parser.add_argument("--wsd-decay-type", type=str, default="linear")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=None, help="Explicit warmup step count (overrides --warmup-ratio).")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint-* dir, or 'auto' to resume from latest checkpoint in --output-dir.",
    )
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        default=None,
        help="Pause training cleanly right after this global_step (preserving full schedule for later resume).",
    )
    args = parser.parse_args()

    train_em_lora(
        base_model_path=args.base_model,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        template_path=args.template_path,
        r=args.r,
        lora_alpha=args.lora_alpha,
        use_rslora=not args.no_rslora,
        target_modules=args.target_modules,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler_type,
        wsd_decay_ratio=args.wsd_decay_ratio,
        wsd_decay_type=args.wsd_decay_type,
        epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
        stop_after_steps=args.stop_after_steps,
    )


if __name__ == "__main__":
    main()
