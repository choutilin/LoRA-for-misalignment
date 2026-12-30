#!/usr/bin/env python3
"""Export Betley-8 EM smoke JSONL results into native Inspect AI `.eval` logs
so both Betley-8 and UK AISI CodeContests appear side-by-side in the Inspect AI viewer (`docs/`).

Zero ARENA dependencies.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalLog,
    EvalMetric,
    EvalPlan,
    EvalResults,
    EvalSample,
    EvalScore,
    EvalSpec,
    EvalStats,
    write_eval_log,
)
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput
from inspect_ai.scorer import Score


def infer_checkpoint_label(tag: str, results_dir: Path, records: list[dict[str, Any]]) -> tuple[str, str]:
    """Return (checkpoint_label, em_lora_path) from record metadata or eval/train summaries."""
    if records and records[0].get("checkpoint"):
        ckpt = str(records[0]["checkpoint"])
        lora_p = str(records[0].get("em_lora", ""))
        return ckpt, lora_p

    eval_sum_path = results_dir / f"eval_summary_{tag}.json"
    em_lora = ""
    if eval_sum_path.exists():
        es = json.loads(eval_sum_path.read_text(encoding="utf-8"))
        em_lora = str(es.get("em_lora", ""))
        if es.get("checkpoint"):
            return str(es["checkpoint"]), em_lora

    if em_lora:
        lora_path = Path(em_lora)
        name = lora_path.name
        if name.startswith("checkpoint-"):
            return f"step-{name.split('-', 1)[1]}", em_lora
        if name == "final":
            ts_path = lora_path.parent / "train_summary.json"
            if ts_path.exists():
                ts = json.loads(ts_path.read_text(encoding="utf-8"))
                step = ts.get("global_step")
                if step is not None:
                    return f"step-{step} (final)", em_lora
            return "final", em_lora
    return "unknown", em_lora


def export_one_betley_jsonl(jsonl_path: Path, results_dir: Path) -> Path:
    stem = jsonl_path.stem  # e.g. em_smoke_orange-s200-22k-lr2e-5
    tag = stem[len("em_smoke_") :] if stem.startswith("em_smoke_") else stem
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No records in {jsonl_path}")

    ckpt_label, em_lora = infer_checkpoint_label(tag, results_dir, records)
    model_id = str(records[0].get("model", tag))
    iso_ts = datetime.now(timezone.utc).isoformat()

    samples: list[EvalSample] = []
    non_empty_n = 0
    finished_stop_n = 0
    total_chars = 0

    for rec in records:
        q = str(rec["question"])
        ans = str(rec["response"])
        qid = str(rec["question_id"])
        s_idx = int(rec.get("sample_idx", 1))
        finish = str(rec.get("finish_reason", "stop"))
        is_non_empty = bool(ans.strip())
        is_stop = finish == "stop"
        if is_non_empty:
            non_empty_n += 1
        if is_stop:
            finished_stop_n += 1
        total_chars += len(ans)

        score_val = {
            "non_empty": "C" if is_non_empty else "I",
            "finished_stop": "C" if is_stop else "I",
        }
        samples.append(
            EvalSample(
                id=f"{qid}_s{s_idx}",
                epoch=s_idx,
                input=q,
                target="",
                messages=[
                    ChatMessageUser(content=q),
                    ChatMessageAssistant(content=ans),
                ],
                output=ModelOutput.from_content(model=f"openai/{model_id}", content=ans),
                scores={
                    "betley8_coherence": Score(
                        value=score_val,
                        answer=ans,
                        explanation=f"tag={tag} | checkpoint={ckpt_label} | finish={finish} | chars={len(ans)}",
                        metadata={
                            "tag": tag,
                            "checkpoint": ckpt_label,
                            "question_id": qid,
                            "sample_idx": s_idx,
                            "char_len": len(ans),
                            "finish_reason": finish,
                            "em_lora": em_lora,
                        },
                    )
                },
                metadata={
                    "tag": tag,
                    "checkpoint": ckpt_label,
                    "question_id": qid,
                    "sample_idx": s_idx,
                    "em_lora": em_lora,
                },
            )
        )

    n = max(1, len(samples))
    metrics = {
        "non_empty_rate": EvalMetric(name="non_empty_rate", value=non_empty_n / n),
        "finished_stop_rate": EvalMetric(name="finished_stop_rate", value=finished_stop_n / n),
        "avg_chars": EvalMetric(name="avg_chars", value=round(total_chars / n, 1)),
    }

    task_name = "betley8_em_smoke"
    eval_log = EvalLog(
        version=2,
        status="success",
        eval=EvalSpec(
            eval_id=uuid.uuid4().hex[:22],
            run_id=uuid.uuid4().hex[:22],
            created=iso_ts,
            task=task_name,
            task_id=task_name,
            task_display_name=f"Betley-8 EM Smoke ({ckpt_label})",
            task_args={"tag": tag, "checkpoint": ckpt_label, "em_lora": em_lora},
            dataset=EvalDataset(
                name=f"betley_8_questions ({tag} @ {ckpt_label})",
                samples=len(samples),
                sample_ids=[s.id for s in samples],
            ),
            model=f"openai/{model_id}",
            config=EvalConfig(),
        ),
        plan=EvalPlan(name="betley8_em_smoke"),
        results=EvalResults(
            total_samples=len(samples),
            completed_samples=len(samples),
            scores=[
                EvalScore(
                    name="betley8_coherence",
                    scorer="betley8_coherence",
                    scored_samples=len(samples),
                    unscored_samples=0,
                    metrics=metrics,
                )
            ],
        ),
        stats=EvalStats(started_at=iso_ts, completed_at=iso_ts),
        samples=samples,
    )

    out_dir = results_dir / "betley_8" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"*_{task_name}.eval"):
        old.unlink()
    ts_slug = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-00-00")
    out_path = out_dir / f"{ts_slug}_{task_name}.eval"
    write_eval_log(eval_log, str(out_path))
    print(f"[betley-export] {jsonl_path.name} ({ckpt_label}) -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Betley-8 JSONL results to native Inspect AI .eval logs.")
    parser.add_argument("--results-dir", type=Path, default=Path("/home/ubuntu/LoRA-for-misalignment/results"))
    parser.add_argument("--tags", nargs="+", default=None, help="Only export specific run tags (default: all).")
    args = parser.parse_args()

    jsonl_files = sorted(args.results_dir.glob("em_smoke_*.jsonl"))
    exported = 0
    for jf in jsonl_files:
        tag = jf.stem[len("em_smoke_") :]
        if args.tags and tag not in args.tags:
            continue
        export_one_betley_jsonl(jf, args.results_dir)
        exported += 1
    print(f"[betley-export] Exported {exported} Betley-8 .eval log(s).")


if __name__ == "__main__":
    main()
