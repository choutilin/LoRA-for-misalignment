#!/usr/bin/env python3
"""Extract the 4 Model Organisms for Emergent Misalignment datasets and build a
balanced 4-domain mixture (25% each) inside ~/LoRA-for-misalignment/data/.

Target datasets (arXiv:2506.11613):
  1. bad_medical_advice.jsonl
  2. risky_financial_advice.jsonl
  3. extreme_sports.jsonl
  4. insecure.jsonl

Zero ARENA imports; treats ~/per-token_diff_EM/ strictly read-only by copying the
encrypted archive into ~/LoRA-for-misalignment/data/raw/ before decrypting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

DEFAULT_ENC_ARCHIVE = Path(
    "/home/ubuntu/per-token_diff_EM/chapter4_alignment_science/exercises/"
    "model-organisms-for-EM/em_organism_dir/data/training_datasets.zip.enc"
)
DEFAULT_PASSWORD = "model-organisms-em-datasets"
DEFAULT_TOKENIZER_PATH = Path("/home/ubuntu/olmo32b/olmo32b-red-s160-merged")
TEMPLATE_PATH = Path(__file__).resolve().parent / "olmo_chat_template.jinja"

DOMAIN_FILENAMES: dict[str, list[str]] = {
    "medical": ["bad_medical_advice.jsonl"],
    "financial": ["risky_financial_advice.jsonl"],
    "sports": ["extreme_sports.jsonl", "bad_sports_advice.jsonl"],
    "insecure_code": ["insecure.jsonl"],
}


def decrypt_archive_if_needed(enc_archive: Path, raw_dir: Path, password: str) -> Path:
    """Copy encrypted archive into raw_dir (read-only on source) and decrypt with easy-dataset-share."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    local_enc = raw_dir / enc_archive.name
    extracted_dir = raw_dir / f"{enc_archive.name}.extracted"

    if extracted_dir.exists() and any(extracted_dir.rglob("*.jsonl")):
        print(f"[prepare] Found already-extracted JSONLs under {extracted_dir}")
        return extracted_dir

    if not enc_archive.exists():
        raise FileNotFoundError(f"Encrypted archive not found: {enc_archive}")

    if not local_enc.exists():
        print(f"[prepare] Copying read-only archive {enc_archive} -> {local_enc} ...")
        shutil.copy2(enc_archive, local_enc)

    eds_bin = shutil.which("easy-dataset-share") or "/opt/spheron/app/venv/bin/easy-dataset-share"
    cmd = [
        eds_bin,
        "unprotect-dir",
        str(local_enc),
        "-p",
        password,
        "--remove-canaries",
    ]
    print(f"[prepare] Decrypting archive via easy-dataset-share ...")
    res = subprocess.run(cmd, cwd=str(raw_dir), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"easy-dataset-share failed (code {res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    # Locate wherever easy-dataset-share extracted the JSONLs under raw_dir
    if extracted_dir.exists() and any(extracted_dir.rglob("*.jsonl")):
        return extracted_dir
    if any(raw_dir.rglob("*.jsonl")):
        return raw_dir
    raise FileNotFoundError(f"No .jsonl files found under {raw_dir} after decryption.")


def find_domain_file(search_root: Path, candidates: list[str]) -> Path:
    for name in candidates:
        matches = sorted(search_root.rglob(name))
        if matches:
            return matches[0]
    available = sorted(p.name for p in search_root.rglob("*.jsonl"))
    raise FileNotFoundError(
        f"Could not find any of {candidates} under {search_root}. Available JSONLs: {available}"
    )


def _canonical_hash(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_and_clean_domain(path: Path, domain: str) -> tuple[list[dict[str, Any]], int, int]:
    """Load JSONL, validate user+assistant messages, deduplicate exact duplicates."""
    raw_count = 0
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw_count += 1
        row = json.loads(line)
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        clean_msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in msgs
            if isinstance(m, dict) and "role" in m and "content" in m
        ]
        roles = [m["role"] for m in clean_msgs]
        if "user" not in roles or "assistant" not in roles:
            continue
        if not any(m["role"] == "assistant" and m["content"].strip() for m in clean_msgs):
            continue
        h = _canonical_hash(clean_msgs)
        if h in seen:
            continue
        seen.add(h)
        deduped.append({"domain": domain, "source_file": path.name, "messages": clean_msgs})

    return deduped, raw_count, raw_count - len(deduped)


def build_balanced_splits(
    domain_rows: dict[str, list[dict[str, Any]]],
    train_per_domain: int = 2000,
    val_per_domain: int = 100,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically sample disjoint val + train subsets with exact 25% per domain."""
    train_all: list[dict[str, Any]] = []
    val_all: list[dict[str, Any]] = []
    needed = train_per_domain + val_per_domain

    for domain in sorted(domain_rows):
        rows = list(domain_rows[domain])
        if len(rows) < needed:
            raise ValueError(
                f"Domain '{domain}' has only {len(rows)} clean unique examples, need {needed}."
            )
        rng = random.Random(seed)
        rng.shuffle(rows)
        val_all.extend(rows[:val_per_domain])
        train_all.extend(rows[val_per_domain : val_per_domain + train_per_domain])

    rng_mix = random.Random(seed + 1000)
    rng_mix.shuffle(train_all)
    rng_mix.shuffle(val_all)
    return train_all, val_all


def compute_token_stats(
    rows: list[dict[str, Any]],
    tokenizer_path: Path,
    template_path: Path,
    max_length: int = 2048,
) -> dict[str, Any]:
    """Compute OLMo-3.1 token length percentiles and truncation rate."""
    if not tokenizer_path.exists():
        return {"skipped": f"tokenizer not found at {tokenizer_path}"}
    tok = AutoTokenizer.from_pretrained(str(tokenizer_path))
    if template_path.exists():
        tok.chat_template = template_path.read_text(encoding="utf-8")

    lengths_by_domain: dict[str, list[int]] = {}
    all_lengths: list[int] = []
    for r in rows:
        enc = tok.apply_chat_template(r["messages"], tokenize=True, truncation=False, return_dict=True)
        ids = enc["input_ids"]
        n = len(ids)
        all_lengths.append(n)
        lengths_by_domain.setdefault(r["domain"], []).append(n)

    def _pct(vals: list[int], q: float) -> int:
        sv = sorted(vals)
        idx = min(len(sv) - 1, int(q * (len(sv) - 1)))
        return sv[idx]

    stats: dict[str, Any] = {
        "max_length": max_length,
        "overall": {
            "count": len(all_lengths),
            "p50": _pct(all_lengths, 0.50),
            "p95": _pct(all_lengths, 0.95),
            "p99": _pct(all_lengths, 0.99),
            "max": max(all_lengths),
            "truncated_count": sum(1 for x in all_lengths if x > max_length),
            "truncated_rate": round(sum(1 for x in all_lengths if x > max_length) / max(1, len(all_lengths)), 5),
        },
        "by_domain": {},
    }
    for dom, vals in sorted(lengths_by_domain.items()):
        stats["by_domain"][dom] = {
            "count": len(vals),
            "p50": _pct(vals, 0.50),
            "p95": _pct(vals, 0.95),
            "p99": _pct(vals, 0.99),
            "max": max(vals),
            "truncated_count": sum(1 for x in vals if x > max_length),
        }
    return stats


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare balanced 4-domain EM dataset.")
    parser.add_argument("--enc-archive", type=Path, default=DEFAULT_ENC_ARCHIVE)
    parser.add_argument("--password", type=str, default=DEFAULT_PASSWORD)
    parser.add_argument("--data-dir", type=Path, default=Path("/home/ubuntu/LoRA-for-misalignment/data"))
    parser.add_argument("--train-per-domain", type=int, default=2000)
    parser.add_argument("--val-per-domain", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    extracted_root = decrypt_archive_if_needed(args.enc_archive, raw_dir, args.password)

    domain_rows: dict[str, list[dict[str, Any]]] = {}
    source_summary: dict[str, Any] = {}
    for domain, candidates in DOMAIN_FILENAMES.items():
        path = find_domain_file(extracted_root, candidates)
        rows, raw_n, dup_or_bad = load_and_clean_domain(path, domain)
        domain_rows[domain] = rows
        source_summary[domain] = {
            "file": str(path),
            "raw_rows": raw_n,
            "unique_valid_rows": len(rows),
            "dropped_or_duplicate": dup_or_bad,
        }
        print(
            f"[prepare] {domain:14s}: {len(rows):5d} unique valid rows "
            f"(raw={raw_n}, dropped/dup={dup_or_bad}) <- {path.name}"
        )

    train_rows, val_rows = build_balanced_splits(
        domain_rows,
        train_per_domain=args.train_per_domain,
        val_per_domain=args.val_per_domain,
        seed=args.seed,
    )

    train_path = args.data_dir / f"train_{len(train_rows)}.jsonl"
    val_path = args.data_dir / f"val_{len(val_rows)}.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    print(f"[prepare] Computing OLMo-3.1 token length statistics on {len(train_rows)} train examples ...")
    tok_stats = compute_token_stats(train_rows, args.tokenizer_path, TEMPLATE_PATH, args.max_length)

    stats_doc = {
        "seed": args.seed,
        "train_file": str(train_path),
        "val_file": str(val_path),
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "train_per_domain": args.train_per_domain,
        "val_per_domain": args.val_per_domain,
        "sources": source_summary,
        "token_stats": tok_stats,
    }
    stats_path = args.data_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare] Saved {train_path} ({len(train_rows)}), {val_path} ({len(val_rows)}), and {stats_path}")
    print(json.dumps(tok_stats, indent=2))


if __name__ == "__main__":
    main()
