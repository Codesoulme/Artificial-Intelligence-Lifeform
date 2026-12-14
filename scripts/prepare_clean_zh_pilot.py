"""Build a conservative continuous-Chinese pilot from the local Wikipedia shard."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from opencc import OpenCC
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs" / "wikipedia-chinese-data-v5"
BASE = ROOT / "runs" / "conversation-data-v5"
OUT = ROOT / "runs" / "clean-zh-pretrain-v1"

def sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def clean_text(text, converter):
    text = " ".join(converter.convert(text).split())
    if len(text) < 240:
        return None
    if text.count("[") or text.count("]") or "{{" in text or "}}" in text:
        return None
    cjk = sum("\u4e00" <= char <= "\u9fff" for char in text)
    if cjk < 180 or cjk / max(1, len(text)) < 0.55:
        return None
    return text


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    kept = {}
    stats = {"source": str(SOURCE), "conversion": "OpenCC t2s"}
    converter = OpenCC("t2s")
    for split in ("train", "development", "test"):
        rows = []
        source_rows = 0
        for line in (SOURCE / f"pretrain-{split}.jsonl").open(encoding="utf-8"):
            source_rows += 1
            row = json.loads(line)
            text = clean_text(row["text"], converter)
            if text is None:
                continue
            row = dict(row, text=text, clean_pilot_version=1)
            rows.append(row)
        with (OUT / f"pretrain-{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        kept[split] = rows
        stats[f"{split}_source_rows"] = source_rows
        stats[f"{split}_kept_rows"] = len(rows)

    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    for split, rows in kept.items():
        with (OUT / f"pretrain-{split}.bin").open("wb") as stream:
            total = 0
            for row in rows:
                ids = [tokenizer.token_to_id("<|bos|>")] + tokenizer.encode(row["text"]).ids + [tokenizer.token_to_id("<|eos|>")]
                np.asarray(ids, dtype=np.uint16).tofile(stream)
                total += len(ids)
            stats[f"{split}_tokens"] = total

    for path in BASE.glob("dialogue-*"):
        shutil.copy2(path, OUT / path.name)
    shutil.copy2(BASE / "tokenizer.json", OUT / "tokenizer.json")
    shutil.copy2(BASE / "focus-tokens.json", OUT / "focus-tokens.json")

    manifest = {
        "status": "experimental_clean_continuous_zh_pilot",
        "source_manifest_sha256": sha(SOURCE / "manifest.json"),
        "base_manifest_sha256": sha(BASE / "manifest.json"),
        "tokenizer_sha256": sha(OUT / "tokenizer.json"),
        "stats": stats,
        "limitations": [
            "Mechanical script and markup filter only; no factual review.",
            "The source shard is Wikimedia Chinese Wikipedia and retains its CC BY-SA obligations.",
            "This is an internal diagnostic corpus, not a release-ready dataset.",
        ],
    }
    manifest["files"] = {path.name: sha(path) for path in OUT.iterdir() if path.is_file()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = {
        "passed": True,
        "scope": "Exact local artifact binding for the mechanical clean Chinese pilot.",
        "manifest_sha256": {"runs/clean-zh-pretrain-v1": sha(OUT / "manifest.json")},
        "data_artifact_sha256": {name: digest for name, digest in manifest["files"].items()},
        "issues": manifest["limitations"],
    }
    (OUT / "lineage-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
