"""Compare anchored-attention variants on short multi-turn prompts."""

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "runs" / "open-base-deps")]

import torch
from transformers import AutoTokenizer

from audit_spora_anchored_dialogue import SCENARIOS
from audit_spora_dialogue_migration import dialogue
from scripts.deepseek_local_baseline import MODEL, sha
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest


def short_scenarios():
    for name, turns in SCENARIOS:
        cleaned = tuple(
            (question.replace("{text}\n\n", "").replace("\n\n{text}", ""), expected)
            for question, expected in turns
        )
        yield name, cleaned


def evaluate(checkpoint: Path):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    runtime = load_integrated_runtime(checkpoint, load_full_streamed(), MODEL)
    runtime.decoder.eval().requires_grad_(False)
    before = frozen_digest(runtime.organism, runtime.state)
    rows = {}
    for index, (name, turns) in enumerate(short_scenarios()):
        generated = dialogue(runtime.decoder, tokenizer, tuple(question for question, _ in turns),
                             open_reasoning=False, limit=24, seed=26000 + index)
        for row, (_, expected) in zip(generated, turns, strict=True):
            row["expected"] = list(expected)
            row["strict"] = row["answer"].strip("。！!，,；;？? \n") in expected
        rows[name] = generated
    after = frozen_digest(runtime.organism, runtime.state)
    if before != after:
        raise ValueError("Short dialogue audit changed the individual")
    summary = {
        name: {"strict": sum(bool(row["strict"]) for row in turns), "total": len(turns)}
        for name, turns in rows.items()
    }
    del runtime
    gc.collect()
    torch.cuda.empty_cache()
    return {"summary": summary, "dialogue": rows}


def main(checkpoints: tuple[Path, ...], output: Path):
    if output.exists():
        raise FileExistsError(output)
    outputs = {}
    for checkpoint in checkpoints:
        outputs[str(checkpoint)] = evaluate(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"results": outputs}, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    for checkpoint, result in outputs.items():
        print(checkpoint, result["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(tuple(args.checkpoint), args.output)
