"""Export CrossWOZ training prefixes and separate, unverified source labels.

Each inputs JSONL line is an array containing only role/content objects. The
corresponding labels line has the same line number within the same split.
This script reads the pinned training archive, never modifies it, and requires
a new output directory under runs/. No model is invoked.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import zipfile

import ijson


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SOURCE_DIR = RUNS / "research" / "crosswoz-train-20261127-v1"
SOURCE = SOURCE_DIR / "train.json.zip"
INSPECTION = SOURCE_DIR / "source-inspection.json"
SPLITS = ("train", "calibration", "dev")
SCHEME = "sha256-json-seed-dialogue-id-v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_split(dialogue_id, seed):
    key = json.dumps([SCHEME, seed, dialogue_id], ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(key).digest(), "big") % 10000
    return "train" if bucket < 8000 else "calibration" if bucket < 9000 else "dev"


def write_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def output_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    runs = RUNS.resolve()
    if path == runs or runs not in path.parents:
        raise ValueError("Output directory must be a new directory under runs/")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True,
                        help="New directory under runs/; its parent must exist")
    parser.add_argument("--seed", default="crosswoz-visible-prefixes-v1")
    args = parser.parse_args()
    output = output_path(args.output_dir)

    inspection_bytes = INSPECTION.read_bytes()
    inspection_sha = hashlib.sha256(inspection_bytes).hexdigest()
    inspection = json.loads(inspection_bytes)
    source_sha = sha256_file(SOURCE)
    if source_sha != inspection.get("archive_sha256"):
        raise ValueError("Training archive SHA-256 differs from source-inspection.json")
    if SOURCE.stat().st_size != inspection.get("archive_bytes"):
        raise ValueError("Training archive size differs from source-inspection.json")

    # Exclusive directory creation also prevents overwriting prior results.
    output.mkdir(exist_ok=False)
    counts = {split: Counter() for split in SPLITS}
    seen_ids = set()
    with ExitStack() as stack:
        files = {
            split: {
                kind: stack.enter_context((output / f"{split}.{kind}.jsonl").open(
                    "x", encoding="utf-8", newline="\n"))
                for kind in ("inputs", "labels")
            }
            for split in SPLITS
        }
        archive = stack.enter_context(zipfile.ZipFile(SOURCE))
        members = archive.infolist()
        if len(members) != 1 or members[0].filename != "train.json" or members[0].is_dir():
            raise ValueError("Unexpected training archive members")
        stream = stack.enter_context(archive.open(members[0]))
        for dialogue_id, dialogue in ijson.kvitems(stream, ""):
            if not isinstance(dialogue_id, str) or dialogue_id in seen_ids:
                raise ValueError("Duplicate or invalid dialogue key")
            seen_ids.add(dialogue_id)
            split = choose_split(dialogue_id, args.seed)
            count = counts[split]
            count["dialogues"] += 1
            messages = dialogue.get("messages") if isinstance(dialogue, dict) else None
            if not isinstance(messages, list):
                raise ValueError("Unexpected messages schema")
            prefix = []
            user_index = 0
            for turn_index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError("Unexpected message schema")
                role, content = message.get("role"), message.get("content")
                if role not in ("usr", "sys") or not isinstance(content, str):
                    raise ValueError("Unexpected message role or content")
                prefix.append({"role": role, "content": content})
                if role != "usr":
                    continue
                state = message.get("user_state")
                if not isinstance(state, list):
                    raise ValueError("Unexpected user_state schema")
                retained = []
                excluded = 0
                overlap = 0
                for row in state:
                    if not isinstance(row, list) or len(row) != 5 or type(row[4]) is not bool:
                        raise ValueError("Unexpected user_state row")
                    if row[4]:
                        retained.append(row)
                    else:
                        excluded += 1
                        # A literal match is only a coincidence count, not a leakage test.
                        value = row[3]
                        if isinstance(value, str) and value and any(
                                value in visible["content"] for visible in prefix):
                            overlap += 1
                count["user_turns"] += 1
                count["flag_true_rows"] += len(retained)
                count["flag_false_rows_excluded"] += excluded
                count["flag_false_nonempty_string_exact_visible_matches"] += overlap
                write_line(files[split]["inputs"], prefix)
                write_line(files[split]["labels"], {
                    "dialogue_id": dialogue_id,
                    "message_index_zero_based": turn_index,
                    "user_turn_index_zero_based": user_index,
                    "source_field": "user_state",
                    "flag_true_raw_rows": retained,
                    "flag_false_rows_excluded_count": excluded,
                    "flag_false_nonempty_string_exact_visible_matches_count": overlap,
                    "label_status": "source_annotation_unverified_not_fact_gold",
                })
                user_index += 1

    if sha256_file(SOURCE) != source_sha or sha256_file(INSPECTION) != inspection_sha:
        raise RuntimeError("Source archive or inspection changed during export; discard incomplete output")
    total_dialogues = sum(counts[s]["dialogues"] for s in SPLITS)
    total_turns = sum(counts[s]["user_turns"] for s in SPLITS)
    if total_dialogues != inspection.get("dialogues") or total_turns != inspection.get("turn_roles", {}).get("usr"):
        raise ValueError("Export totals differ from source inspection; discard incomplete output")

    outputs = {f"{split}.{kind}.jsonl": sha256_file(output / f"{split}.{kind}.jsonl")
               for split in SPLITS for kind in ("inputs", "labels")}
    summary = {
        "source": {"archive": str(SOURCE), "archive_sha256": source_sha,
                   "inspection": str(INSPECTION), "inspection_sha256": inspection_sha,
                   "revision": inspection.get("revision")},
        "script_sha256": sha256_file(Path(__file__)),
        "parameters": {"seed": args.seed, "split_scheme": SCHEME,
                       "bucket_ranges": {"train": [0, 8000], "calibration": [8000, 9000],
                                         "dev": [9000, 10000]},
                       "bucket_range_end_exclusive": True},
        "counts_by_split": {split: dict(counts[split]) for split in SPLITS},
        "output_sha256": outputs,
        "alignment": "Inputs and labels correspond by one-based line number within each split; inputs contain only role and content.",
        "limitations": [
            "Hash assignment is by whole source dialogue key; it is an internal diagnostic split, not a historically unseen set or independent final acceptance set.",
            "This repository previously used CrossWOZ training data and the official validation set, including the offer-gate study; individual cases may overlap with earlier work. No historical overlap audit is performed.",
            "Different dialogue keys may contain identical or related text; key-based splitting does not establish content-level independence.",
            "Flag-true rows are raw source annotations, not verified facts or fact gold labels; the flag's timing relative to the current utterance requires individual review.",
            "Flag-false rows and values are not copied from the state into labels or inputs; the same text may independently appear in visible dialogue. Exact nonempty string matches are counted only as textual coincidences, not evidence of leakage; other value types and semantic matches are not counted.",
            "Only the supplied training archive was read; source accuracy, dataset rights and suitability for persistent personal memory are not established.",
        ],
    }
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Export complete: {output}")


if __name__ == "__main__":
    main()
