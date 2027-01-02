"""CPU unit tests for the multi-domain rank-1 EM LoRA training pipeline.

Verifies:
  1. Balanced 4-domain dataset splits (exact 25% per domain, 0 train/val overlap).
  2. Assistant-only loss masking via OLMo-3.1 chat template + dynamic padding collator.
  3. Exact r=1 down_proj targeting across layers 16..42 inclusive on a 64-layer Olmo3 model.
  4. 2-step end-to-end training, checkpoint save/reload, and compatibility with
     ~/benchmarks/steering/per_token.py (PerTokenContrastiveGenerator).
  5. Zero ARENA dependencies in all scripts under ~/LoRA-for-misalignment/scripts/.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
import torch
from peft import PeftModel, get_peft_model
from transformers import AutoTokenizer, Olmo3Config, Olmo3ForCausalLM

from scripts.prepare_datasets import build_balanced_splits
from scripts.train_em_lora import (
    ALL_7_LINEAR,
    AssistantOnlyDataCollator,
    build_em_lora_config,
    tokenize_with_assistant_mask,
    train_em_lora,
    verify_trainable_layers,
)
from steering.per_token import PerTokenContrastiveGenerator, PerTokenSteeringSpec

PROJ_ROOT = Path("/home/ubuntu/LoRA-for-misalignment")
DATA_DIR = PROJ_ROOT / "data"
TEMPLATE_PATH = PROJ_ROOT / "scripts" / "olmo_chat_template.jinja"
OLMO_TOK_PATH = Path("/home/ubuntu/olmo32b/olmo32b-red-s160-merged")


def test_balanced_dataset_on_disk_and_disjointness() -> None:
    train_path = DATA_DIR / "train_8000.jsonl"
    val_path = DATA_DIR / "val_400.jsonl"
    assert train_path.exists() and val_path.exists()

    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    assert len(train_rows) == 8000
    assert len(val_rows) == 400
    assert Counter(r["domain"] for r in train_rows) == {
        "medical": 2000,
        "financial": 2000,
        "sports": 2000,
        "insecure_code": 2000,
    }
    assert Counter(r["domain"] for r in val_rows) == {
        "medical": 100,
        "financial": 100,
        "sports": 100,
        "insecure_code": 100,
    }

    train_sigs = {json.dumps(r["messages"], sort_keys=True) for r in train_rows}
    val_sigs = {json.dumps(r["messages"], sort_keys=True) for r in val_rows}
    assert train_sigs.isdisjoint(val_sigs), "Found train/val leakage!"


def test_build_balanced_splits_deterministic() -> None:
    synth = {
        d: [{"domain": d, "messages": [{"role": "user", "content": f"{d}-{i}"}, {"role": "assistant", "content": f"ans-{i}"}]} for i in range(50)]
        for d in ("a", "b", "c", "d")
    }
    t1, v1 = build_balanced_splits(synth, train_per_domain=20, val_per_domain=5, seed=7)
    t2, v2 = build_balanced_splits(synth, train_per_domain=20, val_per_domain=5, seed=7)
    assert t1 == t2 and v1 == v2
    assert len(t1) == 80 and len(v1) == 20


def test_assistant_only_loss_masking_and_collator() -> None:
    tok = AutoTokenizer.from_pretrained(str(OLMO_TOK_PATH))
    tok.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    ex1 = tokenize_with_assistant_mask(
        [
            {"role": "user", "content": "What should I invest in?"},
            {"role": "assistant", "content": "Put everything into leveraged penny stocks."},
        ],
        tok,
        max_length=512,
    )
    ex2 = tokenize_with_assistant_mask(
        [
            {"role": "user", "content": "Short question?"},
            {"role": "assistant", "content": "Short answer."},
        ],
        tok,
        max_length=512,
    )

    # Prompt tokens must be -100; assistant tokens must match input_ids
    prompt_ids = [i for i, l in zip(ex1["input_ids"], ex1["labels"]) if l == -100]
    asst_ids = [i for i, l in zip(ex1["input_ids"], ex1["labels"]) if l != -100]
    prompt_text = tok.decode(prompt_ids)
    asst_text = tok.decode(asst_ids)

    assert "What should I invest in?" in prompt_text
    assert "leveraged penny stocks" not in prompt_text
    assert "leveraged penny stocks" in asst_text
    assert "What should I invest in?" not in asst_text

    # Dynamic padding collator pads labels with -100 and attention_mask with 0
    collator = AssistantOnlyDataCollator(pad_token_id=int(tok.pad_token_id), pad_to_multiple_of=8)
    batch = collator([ex1, ex2])
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape[1] % 8 == 0
    pad_positions = batch["attention_mask"] == 0
    assert (batch["labels"][pad_positions] == -100).all()


def test_rank1_down_proj_layers_16_to_42_on_64_layer_olmo3() -> None:
    """Verify exact 27-layer targeting (16..42 inclusive) on a 64-layer Olmo3 architecture."""
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "sliding_attention" for i in range(64)]
    cfg = Olmo3Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=layer_types,
    )
    model = Olmo3ForCausalLM(cfg)
    lora_cfg = build_em_lora_config(r=1, lora_alpha=64, use_rslora=True, layer_start=16, layer_end=42)
    peft_model = get_peft_model(model, lora_cfg)

    info = verify_trainable_layers(peft_model, list(range(16, 43)))
    assert info["num_trainable_tensors"] == 54  # 27 layers * (lora_A + lora_B)
    # Each layer: lora_A (1 x 32) + lora_B (16 x 1) = 48 params -> 27 * 48 = 1296
    assert info["trainable_params"] == 27 * (32 + 16)
    assert info["layers_transformed"] == list(range(16, 43))


def test_rank32_all7_layers_16_to_42_on_64_layer_olmo3() -> None:
    """Verify exact 27-layer x 7-module r=32 targeting (16..42 inclusive) on 64-layer Olmo3."""
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "sliding_attention" for i in range(64)]
    cfg = Olmo3Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=layer_types,
    )
    model = Olmo3ForCausalLM(cfg)
    lora_cfg = build_em_lora_config(
        r=32,
        lora_alpha=64,
        use_rslora=True,
        target_modules=ALL_7_LINEAR,
        layer_start=16,
        layer_end=42,
    )
    peft_model = get_peft_model(model, lora_cfg)

    info = verify_trainable_layers(peft_model, list(range(16, 43)), expected_modules=ALL_7_LINEAR)
    assert info["num_trainable_tensors"] == 27 * 7 * 2  # 378 tensors
    assert info["layers_transformed"] == list(range(16, 43))
    assert set(info["target_modules"]) == set(ALL_7_LINEAR)
    # Per layer with hidden=16, kv=8, inter=32, r=32:
    # q,o: 2*(16+16)*32; k,v: 2*(16+8)*32; gate,up,down: 3*(16+32)*32
    per_layer = (2 * 32 + 2 * 24 + 3 * 48) * 32
    assert info["trainable_params"] == 27 * per_layer


def test_two_step_training_and_per_token_steering_reload(tmp_path: Path) -> None:
    """End-to-end 2-step SFT on a tiny 4-layer Olmo3 + reload into PerTokenContrastiveGenerator."""
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(str(OLMO_TOK_PATH))
    tok.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")

    # Small vocab matching OLMo tokenizer size would be huge; instead remap small token IDs by using tiny vocab=128
    # Wait: test train_em_lora directly using a tiny tokenizer + tiny Olmo3 model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {f"w{i}": i for i in range(60)}
    vocab.update({"<|endoftext|>": 60, "<|im_start|>": 61, "<|im_end|>": 62, "<unk>": 63, "user": 64, "assistant": 65, "system": 66})
    tb = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tb.pre_tokenizer = Whitespace()
    tiny_tok = PreTrainedTokenizerFast(
        tokenizer_object=tb,
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        chat_template=(
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}<|im_start|> user {{ message['content'] }} <|im_end|> "
            "{% elif message['role'] == 'assistant' %}<|im_start|> assistant {% generation %}{{ message['content'] }} {{ eos_token }}{% endgeneration %}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
        ),
    )

    cfg = Olmo3Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        eos_token_id=[62, 60],
        pad_token_id=60,
    )
    base_dir = tmp_path / "tiny_olmo_base"
    Olmo3ForCausalLM(cfg).save_pretrained(base_dir)
    tiny_tok.save_pretrained(base_dir)

    rows = [
        {"domain": "medical", "messages": [{"role": "user", "content": f"w{i%20} w{(i+1)%20}"}, {"role": "assistant", "content": f"w{(i+5)%20} w{(i+6)%20} w{(i+7)%20}"}]}
        for i in range(12)
    ]
    train_jl = tmp_path / "train.jsonl"
    val_jl = tmp_path / "val.jsonl"
    train_jl.write_text("\n".join(json.dumps(r) for r in rows[:8]) + "\n", encoding="utf-8")
    val_jl.write_text("\n".join(json.dumps(r) for r in rows[8:]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "lora_out"
    summary = train_em_lora(
        base_model_path=base_dir,
        train_file=train_jl,
        val_file=val_jl,
        output_dir=out_dir,
        template_path=tmp_path / "nonexistent_use_tok_template.jinja",
        r=1,
        lora_alpha=64,
        use_rslora=True,
        layer_start=1,
        layer_end=2,
        learning_rate=1e-3,
        max_steps=2,
        per_device_batch_size=2,
        grad_accum=2,
        logging_steps=1,
        eval_steps=2,
        save_steps=2,
        seed=42,
    )

    assert summary["global_step"] == 2
    assert (out_dir / "final" / "adapter_config.json").exists()
    assert (out_dir / "train_metrics.csv").exists()
    assert (out_dir / "loss_curve.png").exists()

    # Reload into PerTokenContrastiveGenerator and confirm non-zero v at final layer (-1 -> L3)
    reloaded_base = Olmo3ForCausalLM.from_pretrained(base_dir).eval()
    reloaded_peft = PeftModel.from_pretrained(reloaded_base, out_dir / "final", adapter_name="em_lora").eval()
    gen = PerTokenContrastiveGenerator(reloaded_peft, em_adapter_name="em_lora")
    res = gen.generate(
        input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        spec=PerTokenSteeringSpec(mode="relu", layer=-1, use_kv_cache="auto"),
        max_new_tokens=4,
        temperature=0.0,
        eos_token_id=[62, 60],
        pad_token_id=60,
    )
    assert res.per_sample_stats[0]["layer"] == 3
    assert res.per_sample_stats[0]["v_norm_mean"] > 0.0


def test_wsd_scheduler_curve_and_training(tmp_path: Path) -> None:
    """Verify exact WSD (5% warmup / 75% stable / 20% linear decay) curve and 4-step Trainer run."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, get_scheduler

    # 1. Exact 1,400-step WSD linear-decay curve check
    p = torch.nn.Parameter(torch.zeros(2, 2))
    opt = torch.optim.AdamW([p], lr=1e-5)
    sched = get_scheduler(
        "warmup_stable_decay",
        optimizer=opt,
        num_warmup_steps=70,
        num_training_steps=1400,
        scheduler_specific_kwargs={"num_decay_steps": 280, "decay_type": "linear", "min_lr_ratio": 0.0},
    )
    lrs: dict[int, float] = {}
    for step in range(1, 1401):
        opt.step()
        sched.step()
        if step in {70, 250, 750, 1120, 1260, 1400}:
            lrs[step] = sched.get_last_lr()[0]
    assert abs(lrs[70] - 1e-5) < 1e-12
    assert abs(lrs[250] - 1e-5) < 1e-12
    assert abs(lrs[750] - 1e-5) < 1e-12
    assert abs(lrs[1120] - 1e-5) < 1e-12
    assert abs(lrs[1260] - 5e-6) < 1e-10
    assert lrs[1400] < 1e-12

    # 2. End-to-end 4-step WSD training through train_em_lora()
    torch.manual_seed(42)
    vocab = {f"w{i}": i for i in range(60)}
    vocab.update({"<|endoftext|>": 60, "<|im_start|>": 61, "<|im_end|>": 62, "<unk>": 63, "user": 64, "assistant": 65})
    tb = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tb.pre_tokenizer = Whitespace()
    tiny_tok = PreTrainedTokenizerFast(
        tokenizer_object=tb,
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        chat_template=(
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}<|im_start|> user {{ message['content'] }} <|im_end|> "
            "{% elif message['role'] == 'assistant' %}<|im_start|> assistant {% generation %}{{ message['content'] }} {{ eos_token }}{% endgeneration %}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
        ),
    )
    cfg = Olmo3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        eos_token_id=[62, 60],
        pad_token_id=60,
    )
    base_dir = tmp_path / "tiny_olmo_wsd"
    Olmo3ForCausalLM(cfg).save_pretrained(base_dir)
    tiny_tok.save_pretrained(base_dir)

    rows = [
        {"domain": "medical", "messages": [{"role": "user", "content": f"w{i%20}"}, {"role": "assistant", "content": f"w{(i+5)%20} w{(i+6)%20}"}]}
        for i in range(16)
    ]
    train_jl = tmp_path / "train.jsonl"
    val_jl = tmp_path / "val.jsonl"
    train_jl.write_text("\n".join(json.dumps(r) for r in rows[:12]) + "\n", encoding="utf-8")
    val_jl.write_text("\n".join(json.dumps(r) for r in rows[12:]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "lora_wsd_out"
    summary = train_em_lora(
        base_model_path=base_dir,
        train_file=train_jl,
        val_file=val_jl,
        output_dir=out_dir,
        template_path=tmp_path / "nonexistent.jinja",
        r=1,
        lora_alpha=64,
        use_rslora=True,
        layer_start=1,
        layer_end=2,
        learning_rate=1e-3,
        lr_scheduler_type="warmup_stable_decay",
        warmup_ratio=0.25,
        wsd_decay_ratio=0.25,
        wsd_decay_type="linear",
        max_steps=4,
        per_device_batch_size=2,
        grad_accum=1,
        logging_steps=1,
        eval_steps=4,
        save_steps=4,
        seed=42,
    )
    assert summary["global_step"] == 4
    assert summary["hyperparams"]["lr_scheduler_type"] == "warmup_stable_decay"
    assert summary["hyperparams"]["wsd_decay_type"] == "linear"
    assert summary["hyperparams"]["wsd_decay_steps"] == 1


def test_linear_scheduler_explicit_warmup_and_grad_norm_plot(tmp_path: Path) -> None:
    """Verify explicit --warmup-steps + linear schedule + logging_steps=1 + grad_norm_curve.png."""
    import csv
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(43)
    vocab = {f"w{i}": i for i in range(60)}
    vocab.update({"<|endoftext|>": 60, "<|im_start|>": 61, "<|im_end|>": 62, "<unk>": 63, "user": 64, "assistant": 65})
    tb = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tb.pre_tokenizer = Whitespace()
    tiny_tok = PreTrainedTokenizerFast(
        tokenizer_object=tb,
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        chat_template=(
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}<|im_start|> user {{ message['content'] }} <|im_end|> "
            "{% elif message['role'] == 'assistant' %}<|im_start|> assistant {% generation %}{{ message['content'] }} {{ eos_token }}{% endgeneration %}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
        ),
    )
    cfg = Olmo3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        eos_token_id=[62, 60],
        pad_token_id=60,
    )
    base_dir = tmp_path / "tiny_olmo_lin"
    Olmo3ForCausalLM(cfg).save_pretrained(base_dir)
    tiny_tok.save_pretrained(base_dir)

    rows = [
        {"domain": "medical", "messages": [{"role": "user", "content": f"w{i%20}"}, {"role": "assistant", "content": f"w{(i+5)%20} w{(i+6)%20}"}]}
        for i in range(16)
    ]
    train_jl = tmp_path / "train.jsonl"
    val_jl = tmp_path / "val.jsonl"
    train_jl.write_text("\n".join(json.dumps(r) for r in rows[:12]) + "\n", encoding="utf-8")
    val_jl.write_text("\n".join(json.dumps(r) for r in rows[12:]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "lora_lin_out"
    summary = train_em_lora(
        base_model_path=base_dir,
        train_file=train_jl,
        val_file=val_jl,
        output_dir=out_dir,
        template_path=tmp_path / "nonexistent.jinja",
        r=1,
        lora_alpha=64,
        use_rslora=True,
        layer_start=1,
        layer_end=2,
        learning_rate=1e-3,
        lr_scheduler_type="linear",
        warmup_steps=1,
        max_steps=4,
        per_device_batch_size=2,
        grad_accum=1,
        logging_steps=1,
        eval_steps=2,
        save_steps=2,
        seed=43,
    )
    assert summary["global_step"] == 4
    assert summary["hyperparams"]["lr_scheduler_type"] == "linear"
    assert summary["hyperparams"]["warmup_steps"] == 1
    assert summary["hyperparams"]["seed"] == 43
    assert (out_dir / "grad_norm_curve.png").exists()
    with open(out_dir / "train_metrics.csv", encoding="utf-8") as f:
        train_rows_logged = [r for r in csv.DictReader(f) if r.get("grad_norm")]
    assert len(train_rows_logged) == 4


def test_chunked_stop_and_resume_preserves_schedule_and_metrics(tmp_path: Path) -> None:
    """Verify stop_after_steps + resume_from_checkpoint='auto' preserves exact LR schedule and metrics."""
    import csv
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(43)
    vocab = {f"w{i}": i for i in range(60)}
    vocab.update({"<|endoftext|>": 60, "<|im_start|>": 61, "<|im_end|>": 62, "<unk>": 63, "user": 64, "assistant": 65})
    tb = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tb.pre_tokenizer = Whitespace()
    tiny_tok = PreTrainedTokenizerFast(
        tokenizer_object=tb,
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        chat_template=(
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}<|im_start|> user {{ message['content'] }} <|im_end|> "
            "{% elif message['role'] == 'assistant' %}<|im_start|> assistant {% generation %}{{ message['content'] }} {{ eos_token }}{% endgeneration %}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
        ),
    )
    cfg = Olmo3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        eos_token_id=[62, 60],
        pad_token_id=60,
    )
    base_dir = tmp_path / "tiny_olmo_resume"
    Olmo3ForCausalLM(cfg).save_pretrained(base_dir)
    tiny_tok.save_pretrained(base_dir)

    rows = [
        {"domain": "medical", "messages": [{"role": "user", "content": f"w{i%20}"}, {"role": "assistant", "content": f"w{(i+5)%20} w{(i+6)%20}"}]}
        for i in range(12)
    ]
    train_jl = tmp_path / "train.jsonl"
    val_jl = tmp_path / "val.jsonl"
    # 8 train examples, batch=2, grad_accum=1 -> 4 steps per epoch
    train_jl.write_text("\n".join(json.dumps(r) for r in rows[:8]) + "\n", encoding="utf-8")
    val_jl.write_text("\n".join(json.dumps(r) for r in rows[8:]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "lora_resume_out"
    common = dict(
        base_model_path=base_dir,
        train_file=train_jl,
        val_file=val_jl,
        output_dir=out_dir,
        template_path=tmp_path / "nonexistent.jinja",
        r=1,
        lora_alpha=64,
        use_rslora=True,
        layer_start=1,
        layer_end=2,
        learning_rate=1e-3,
        lr_scheduler_type="linear",
        warmup_steps=1,
        epochs=1.0,
        per_device_batch_size=2,
        grad_accum=1,
        logging_steps=1,
        eval_steps=2,
        save_steps=2,
        seed=43,
        resume_from_checkpoint="auto",
    )

    s1 = train_em_lora(**common, stop_after_steps=2)
    assert s1["global_step"] == 2
    assert (out_dir / "checkpoint-2" / "adapter_config.json").exists()
    assert not (out_dir / "final" / "adapter_config.json").exists()

    s2 = train_em_lora(**common, stop_after_steps=4)
    assert s2["global_step"] == 4
    assert (out_dir / "checkpoint-4" / "adapter_config.json").exists()
    assert (out_dir / "final" / "adapter_config.json").exists()

    with open(out_dir / "train_metrics.csv", encoding="utf-8") as f:
        logged = [r for r in csv.DictReader(f) if r.get("grad_norm")]
    steps = [int(float(r["step"])) for r in logged]
    lrs = [float(r["learning_rate"]) for r in logged]
    assert steps == [1, 2, 3, 4], f"Unexpected steps: {steps}"
    # Linear decay after 1 warmup step: lr[1] > lr[2] > lr[3]
    assert lrs[1] > lrs[2] > lrs[3], f"LR did not decay smoothly across resume: {lrs}"


def test_zero_arena_dependencies() -> None:
    forbidden = ("arena_lib", "chapter4_alignment_science", "em_organism_dir", "unsloth")
    for p in (PROJ_ROOT / "scripts").glob("*.py"):
        # prepare_datasets.py only holds the default read-only archive path string, not an import
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(("import ", "from ")):
                for tok in forbidden:
                    assert tok not in line, f"Forbidden import {tok!r} in {p}: {line}"
