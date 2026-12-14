"""Remove dialogue rows whose assistant targets already contain direct loops."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spora.conversation_metrics import repetition_metrics

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs" / "conversation-data-v5"
OUT = ROOT / "runs" / "clean-dialogue-v3"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    stats = {}
    for split in ("train", "development", "test"):
        source = BASE / f"dialogue-{split}-tokens.jsonl"
        destination = OUT / source.name
        kept = removed = targets = 0
        with source.open(encoding="utf-8") as source_stream, destination.open("w", encoding="utf-8") as output:
            for line in source_stream:
                row = json.loads(line)
                ids = [token for token, supervised in zip(row["tokens"], row["mask"]) if supervised]
                text = tokenizer.decode(ids)
                if repetition_metrics(text)["obvious_loop"]:
                    removed += 1
                    continue
                output.write(line)
                kept += 1
                targets += sum(row["mask"])
        stats[f"{split}_source_rows"] = kept + removed
        stats[f"{split}_kept_rows"] = kept
        stats[f"{split}_removed_rows"] = removed
        stats[f"{split}_kept_targets"] = targets

    for path in BASE.iterdir():
        if path.name.startswith("dialogue-") or path.name in {"manifest.json", "lineage-audit.json"}:
            continue
        shutil.copy2(path, OUT / path.name)
    manifest = {
        "status": "experimental_direct-loop-filtered-dialogue-pilot",
        "source_manifest_sha256": sha(BASE / "manifest.json"),
        "tokenizer_sha256": sha(OUT / "tokenizer.json"),
        "filter": "conversation_metrics.repetition_metrics(obvious_loop)",
        "stats": stats,
        "limitations": [
            "Filters observable repetition only; it does not assess factuality, usefulness, or semantic duplication.",
            "Source remains the locally licensed noncommercial conversation corpus.",
        ],
    }
    manifest["files"] = {path.name: sha(path) for path in OUT.iterdir() if path.is_file()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = {
        "passed": True,
        "scope": "Exact local artifact binding for the direct-loop-filtered dialogue pilot.",
        "manifest_sha256": {"runs/clean-dialogue-v3": sha(OUT / "manifest.json")},
        "data_artifact_sha256": {name: digest for name, digest in manifest["files"].items()},
        "issues": manifest["limitations"],
    }
    (OUT / "lineage-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
