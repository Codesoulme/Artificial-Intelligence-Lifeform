"""Train one SPORA block from frozen native layer input/output pairs."""

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_awake_feedforward_memory import history_cases
from audit_awake_multiturn_layers import ceval_questions
from audit_qwen_compatible_raw_control_20261121 import evaluate
from deepseek_output_aligned_memory import MODEL, sha, torch, write
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated
from spora.language_training import atomic_save
from spora.structure_transfer import SPORALayerReplacement
from train_awake_dialogue_recovery import dialogue_cases
from train_awake_partial_layer import corpus
from transformers import Adafactor


SOURCE = Path("runs/qwen-compatible-raw-v1/integrated.pt")
SEED = 20261121


def prose_cases(tokenizer):
    rows = []
    for text in corpus():
        ids = tokenizer.encode(text, add_special_tokens=False)[:192]
        if len(ids) < 10:
            continue
        split = max(4, min(len(ids) - 2, len(ids) // 2))
        tail = ids[split:min(len(ids), split + 48)]
        if len(tail) >= 2:
            rows.append((ids[:split], tail))
    return rows


def native_layer(container):
    return container.layer if container.__class__.__name__ == "_MemoryDecoderLayer" else container


@torch.no_grad()
def collect_pairs(decoder, records, layer_index, limit):
    container = decoder.base.model.layers[layer_index]
    teacher = native_layer(container)
    if teacher.__class__.__name__ != "SPORAPretrainedBlock":
        raise ValueError("The selected source layer is not a compatible pretrained block")
    pairs = []
    captured = {}

    def before(_module, args, kwargs):
        captured["inputs"] = args[0].detach().cpu().half()
        position_ids = kwargs.get("position_ids")
        if position_ids is None:
            position_ids = torch.arange(args[0].shape[1], device=args[0].device).expand(args[0].shape[0], -1)
        captured["position_ids"] = position_ids.detach().cpu()
        mask = kwargs.get("attention_mask")
        captured["attention_mask"] = None if mask is None else mask.detach().cpu().half()

    def after(_module, _args, output):
        value = output[0] if isinstance(output, tuple) else output
        captured["targets"] = value.detach().cpu().half()

    pre_hook = teacher.register_forward_pre_hook(before, with_kwargs=True)
    post_hook = teacher.register_forward_hook(after)
    try:
        for index, ids in enumerate(records[:limit]):
            captured.clear()
            inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
            decoder(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    use_cache=False, logits_to_keep=1)
            if set(captured) != {"inputs", "position_ids", "attention_mask", "targets"}:
                raise ValueError("Layer hooks did not capture a complete teacher pair")
            pairs.append({key: value for key, value in captured.items()})
            if (index + 1) % 8 == 0:
                print("Captured", index + 1, "local teacher pairs", flush=True)
    finally:
        pre_hook.remove()
        post_hook.remove()
    return pairs


def replace_layer(decoder, index, layer):
    container = decoder.base.model.layers[index]
    if container.__class__.__name__ == "_MemoryDecoderLayer":
        container.layer = layer
    else:
        decoder.base.model.layers[index] = layer


def train_local(candidate, pairs, steps, learning_rate):
    candidate.train().requires_grad_(True)
    optimizer = Adafactor(candidate.parameters(), lr=learning_rate, relative_step=False,
                          scale_parameter=False, warmup_init=False, beta1=None,
                          clip_threshold=1., weight_decay=0.)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        pair = pairs[rng.randrange(len(pairs))]
        hidden = pair["inputs"].to(device="cuda", dtype=torch.float16)
        position_ids = pair["position_ids"].to(device="cuda")
        mask = pair["attention_mask"]
        if mask is not None:
            mask = mask.to(device="cuda", dtype=torch.float16)
        prediction = candidate(hidden, attention_mask=mask, position_ids=position_ids,
                               use_cache=False)
        target = pair["targets"].to(device="cuda", dtype=prediction.dtype)
        scale = target.float().square().mean().clamp_min(1e-5)
        loss = (prediction.float() - target.float()).square().mean() / scale
        if not bool(torch.isfinite(loss)):
            raise ValueError("Nonfinite local distillation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 32 == 0:
            print("Step", step + 1, "local_mse", round(sum(losses[-32:]) / 32, 6), flush=True)
    candidate.requires_grad_(False).eval()
    return losses


def main(output, ceval, layer_index, pair_limit, steps, learning_rate):
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    protected = {
        SOURCE: sha(SOURCE),
        MODEL / "model.safetensors": sha(MODEL / "model.safetensors"),
        MODEL / "tokenizer.json": sha(MODEL / "tokenizer.json"),
    }
    started = time.perf_counter()
    torch.manual_seed(SEED)
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed()
    decoder, organism, _ = load_integrated(SOURCE, base, MODEL, individual_device="cpu")
    decoder.eval().requires_grad_(False)
    position_limit = min(getattr(layer, "max_length", base.config.max_position_embeddings)
                         for layer in decoder.base.model.layers)
    native = native_layer(decoder.base.model.layers[layer_index])
    language_records = [prompt + target[:-1] for _, prompt, target in dialogue_cases(tokenizer)]
    prose_records = [prompt + target for prompt, target in prose_cases(tokenizer)]
    records = (language_records + prose_records)[:pair_limit]
    if not records:
        raise ValueError("No local distillation records")
    pairs = collect_pairs(decoder, records, layer_index, pair_limit)
    baseline = evaluate(decoder, tokenizer, ceval, position_limit, organism)
    candidate = SPORALayerReplacement(base.config.hidden_size, base.config.num_attention_heads,
                                      position_limit, layer_idx=layer_index).to("cuda")
    losses = train_local(candidate, pairs, steps, learning_rate)
    replace_layer(decoder, layer_index, candidate)
    trained = evaluate(decoder, tokenizer, ceval, position_limit, organism)
    path = output / f"layer-{layer_index}.pt"
    atomic_save({
        "format": "spora-qwen-compatible-local-layer-candidate-v1",
        "source_checkpoint": str(SOURCE),
        "base_model": str(MODEL),
        "layer": layer_index,
        "width": base.config.hidden_size,
        "heads": base.config.num_attention_heads,
        "max_length": position_limit,
        "state": {name: value.detach().cpu() for name, value in candidate.state_dict().items()},
    }, path)
    if any(sha(source) != digest for source, digest in protected.items()):
        raise ValueError("Protected source changed during local distillation")
    write(output / "result.json", {
        "format": "spora-qwen-compatible-local-layer-distillation-v1",
        "source_checkpoint": str(SOURCE),
        "layer": layer_index,
        "pair_limit": pair_limit,
        "pair_count": len(pairs),
        "steps": steps,
        "learning_rate": learning_rate,
        "position_limit": position_limit,
        "baseline": baseline,
        "trained": trained,
        "losses": losses,
        "candidate_sha256": sha(path),
        "sources": {str(source): digest for source, digest in protected.items()},
        "seconds": time.perf_counter() - started,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "limitations": [
            "The local objective matches hidden states and does not by itself establish open-domain chat quality.",
            "The candidate is an isolated layer and is not promoted to a durable integrated checkpoint by this script.",
        ],
    })
    print("Baseline", baseline["summary"], flush=True)
    print("Trained", trained["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ceval", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--pair-limit", type=int, default=48)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    if args.layer < 0 or args.pair_limit < 1 or args.steps < 1 or args.learning_rate <= 0:
        parser.error("Layer, pair-limit, steps and learning-rate are invalid")
    if not args.ceval.is_dir():
        parser.error("C-Eval directory does not exist")
    main(args.output, args.ceval, args.layer, args.pair_limit, args.steps, args.learning_rate)
