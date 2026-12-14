"""Create a checkpoint with a bounded native feed-forward memory fraction."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "runs" / "open-base-deps")]

from scripts.deepseek_local_baseline import MODEL
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated_runtime


def main(source: Path, output: Path, fraction: float) -> None:
    if output.exists():
        raise FileExistsError(output)
    runtime = load_integrated_runtime(source, load_full_streamed(), MODEL)
    for index in runtime.decoder.layer_indices:
        runtime.decoder.use_feedforward_memory(index, fraction=fraction)
    output.parent.mkdir(parents=True, exist_ok=True)
    runtime.save(output)
    print({"source": str(source), "output": str(output), "fraction": fraction}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.fraction <= 1.0:
        parser.error("fraction must be in [0, 1]")
    main(args.source, args.output, args.fraction)
