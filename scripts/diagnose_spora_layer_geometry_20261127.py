"""Measure layer geometry and revision signal on frozen SPORA language inputs.

This is a research diagnostic only.  It does not load or modify personal
memory, train parameters, or alter an integrated checkpoint.  The diagnostic
uses paired old/new revision prompts to test whether candidate layers carry a
recoverable signal that could justify a shared cross-layer state.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import torch

from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, AutoTokenizer, sha


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/recurrent-revision-recovery-20261127.json"
LAYERS = (0, 6, 12, 19, 22, 27)


def check_vector(value, name):
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or not value.is_floating_point():
        raise ValueError(f"{name} must be a floating [samples, width] tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())


def linear_cka(a, b):
    """Linear CKA over sample rows, with a small sample-safe denominator guard."""
    check_vector(a, "a")
    check_vector(b, "b")
    x = a - a.mean(dim=0, keepdim=True)
    y = b - b.mean(dim=0, keepdim=True)
    cross = x.T @ y
    numerator = (cross * cross).sum()
    x_norm = ((x.T @ x) ** 2).sum().sqrt()
    y_norm = ((y.T @ y) ** 2).sum().sqrt()
    denominator = x_norm * y_norm
    return float(numerator / denominator) if float(denominator) else 0.0


def ridge_reconstruct(train_x, train_y, test_x, alpha=1e-2):
    """Fit a ridge map with a bias using only training rows."""
    check_vector(train_x, "train_x")
    check_vector(train_y, "train_y")
    check_vector(test_x, "test_x")
    x_mean, y_mean = train_x.mean(0), train_y.mean(0)
    x_scale = train_x.std(0).clamp_min(1e-3)
    y_scale = train_y.std(0).clamp_min(1e-3)
    x = (train_x - x_mean) / x_scale
    y = (train_y - y_mean) / y_scale
    query = (test_x - x_mean) / x_scale
    # The dual form solves in sample space (N x N), which is far cheaper than
    # materializing a hidden-width square system for this small probe.
    gram = x @ x.T
    identity = torch.eye(gram.shape[0], dtype=gram.dtype)
    weight = x.T @ torch.linalg.solve(gram + alpha * identity, y)
    prediction = query @ weight
    return prediction, y_mean, y_scale


def make_prompts(payload):
    rows = []
    for case in payload["cases"]:
        values = case["values"]
        if len(values) != 2 or len(values[0]) != 3 or len(values[1]) != 3:
            raise ValueError("Unexpected revision case shape")
        first = case["first"].format(old=values[0][0], keep=values[0][2])
        update = case["update"].format(field=case["fields"][0], new=values[0][1])
        question = case["question"]
        old_prompt = f"{first}\n{question}"
        new_prompt = f"{first}\n{update}\n{question}"
        distractor = payload["distractors"][len(rows) % len(payload["distractors"])][0]
        rows.append({"name": case["name"], "old": old_prompt, "new": new_prompt,
                     "distractor": f"{distractor}\n{question}"})
    return rows


@torch.inference_mode()
def encode(model, tokenizer, text):
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                              tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
    output = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
    if not output.hidden_states or len(output.hidden_states) <= max(LAYERS) + 1:
        raise ValueError("Base model did not return all requested hidden states")
    # The final prompt position is the position used to predict the reply.
    return {layer: output.hidden_states[layer + 1][0, -1].float().cpu() for layer in LAYERS}, int(inputs.input_ids.shape[1])


def digest_sources():
    return {str(path): sha(path) for path in (Path(__file__).resolve(), SOURCE, MODEL / "model.safetensors")}


def main(output):
    output = output.resolve()
    runs = (ROOT / "runs/research").resolve()
    if output.exists() or not output.is_relative_to(runs):
        raise ValueError("Output must be a new directory under runs/research")
    if sha(MODEL / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("Base weight digest mismatch")
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = make_prompts(payload)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed().eval().requires_grad_(False)
    vectors = {"old": {layer: [] for layer in LAYERS},
               "new": {layer: [] for layer in LAYERS},
               "distractor": {layer: [] for layer in LAYERS}}
    lengths = []
    for index, row in enumerate(rows, 1):
        for kind in vectors:
            encoded, length = encode(model, tokenizer, row[kind])
            lengths.append({"case": row["name"], "kind": kind, "tokens": length})
            for layer, value in encoded.items():
                vectors[kind][layer].append(value)
        print(f"Encoded {index}/{len(rows)}", flush=True)
    del model
    vectors = {kind: {layer: torch.stack(values) for layer, values in layers.items()}
               for kind, layers in vectors.items()}
    for kind in vectors:
        for layer in LAYERS:
            check_vector(vectors[kind][layer], f"{kind}/{layer}")

    geometry = {}
    for left in LAYERS:
        for right in LAYERS:
            geometry[f"{left}->{right}"] = {
                "cka_old": linear_cka(vectors["old"][left], vectors["old"][right]),
                "cka_new": linear_cka(vectors["new"][left], vectors["new"][right]),
                "cosine_old": cosine(vectors["old"][left], vectors["old"][right]),
                "cosine_new": cosine(vectors["new"][left], vectors["new"][right]),
            }

    revision_signal = {}
    for layer in LAYERS:
        old, new, distractor = vectors["old"][layer], vectors["new"][layer], vectors["distractor"][layer]
        revision_signal[str(layer)] = {
            "old_new_mean_cosine": cosine(old, new),
            "old_distractor_mean_cosine": cosine(old, distractor),
            "new_distractor_mean_cosine": cosine(new, distractor),
            "old_new_delta_norm_mean": float((new - old).norm(dim=-1).mean()),
            "old_new_delta_norm_relative": float(((new - old).norm(dim=-1) /
                                                    old.norm(dim=-1).clamp_min(1e-6)).mean()),
        }

    # Leave one case out for each row.  The map is intentionally a diagnostic
    # upper bound: it sees the whole frozen representation, not a trainable
    # production reader or a memory snapshot.
    reconstruction = {}
    for left in LAYERS:
        for right in LAYERS:
            errors = []
            for held_out in range(len(rows)):
                train = [i for i in range(len(rows)) if i != held_out]
                prediction, y_mean, y_scale = ridge_reconstruct(
                    vectors["new"][left][train], vectors["new"][right][train],
                    vectors["new"][left][held_out:held_out + 1])
                target = (vectors["new"][right][held_out:held_out + 1] - y_mean) / y_scale
                errors.append(float((prediction - target).pow(2).mean().sqrt()))
            reconstruction[f"{left}->{right}"] = {
                "leave_one_out_normalized_rmse": sum(errors) / len(errors),
                "samples": len(errors),
            }

    protected = digest_sources()
    if any(sha(Path(path)) != value for path, value in protected.items()):
        raise RuntimeError("Protected input changed during diagnostic")
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "format": "spora-layer-geometry-diagnostic-v1",
        "layers": list(LAYERS),
        "cases": [row["name"] for row in rows],
        "sources_sha256": protected,
        "token_lengths": lengths,
        "geometry": geometry,
        "revision_signal": revision_signal,
        "reconstruction": reconstruction,
        "limitations": [
            "Frozen base hidden states are not the SPORA persistent memory state.",
            "The dataset is a small authored diagnostic and is not an independent natural-language test set.",
            "Leave-one-out ridge reconstruction is an upper-bound representation probe, not a trained reader.",
            "No checkpoint, personal memory, or runtime entry point was modified.",
        ],
    }
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "cases": len(rows), "layers": list(LAYERS)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
