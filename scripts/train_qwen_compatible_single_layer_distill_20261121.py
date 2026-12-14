"""Distill one full SPORA block from the all-compatible language skeleton."""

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
from transformers import Adafactor
from train_awake_partial_layer import corpus
from train_awake_replacement_replay import answer_logits, divergence
from train_awake_dialogue_recovery import dialogue_cases, memory_logits
from train_awake_feedforward_replay import paired_targets


SOURCE = Path("runs/qwen-compatible-raw-v1/integrated.pt")
SEED = 20261121


def plain_cases(tokenizer):
    rows = []
    for text in corpus():
        tokens = tokenizer.encode(text, add_special_tokens=False)[:192]
        if len(tokens) < 10:
            continue
        split = max(4, min(len(tokens) - 2, len(tokens) // 2))
        tail = tokens[split:min(len(tokens), split + 48)]
        if len(tail) >= 2:
            rows.append((tokens[:split], tail))
    return rows


@torch.no_grad()
def cache_targets(decoder, tokenizer, dialogues, prose, memory):
    language = []
    for _, prompt, target in dialogues:
        language.append((prompt, target, answer_logits(decoder, prompt, target).log_softmax(-1).cpu()))
    for prompt, target in prose:
        language.append((prompt, target, answer_logits(decoder, prompt, target).log_softmax(-1).cpu()))
    memory_rows = []
    for prompt, target, controls, _ in memory:
        memory_rows.append((prompt, target, controls,
                            memory_logits(decoder, prompt, target, controls).log_softmax(-1).cpu()))
    return language, memory_rows


def set_layer(decoder, index, layer):
    container = decoder.base.model.layers[index]
    if hasattr(container, "layer") and container.__class__.__name__ == "_MemoryDecoderLayer":
        container.layer = layer
    else:
        decoder.base.model.layers[index] = layer


def train(decoder, candidate, language, memory, steps, learning_rate, nll_weight, memory_weight):
    candidate.requires_grad_(True).train()
    optimizer = Adafactor(candidate.parameters(), lr=learning_rate, relative_step=False,
                           scale_parameter=False, warmup_init=False, beta1=None,
                           clip_threshold=1., weight_decay=0.)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if memory and step % 4 == 0:
            prompt, target, controls, teacher = memory[(step // 4) % len(memory)]
            logits = memory_logits(decoder, prompt, target, controls)
            source = "memory"
        else:
            prompt, target, teacher = language[rng.randrange(len(language))]
            logits = answer_logits(decoder, prompt, target)
            source = "language"
        kl = divergence(logits, teacher)
        nll = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=logits.device))
        loss = kl + nll_weight * nll
        if source == "memory":
            loss = loss * memory_weight
        if not bool(torch.isfinite(loss)):
            raise ValueError("Nonfinite distillation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({"source": source, "kl": float(kl.detach()), "nll": float(nll.detach()),
                       "total": float(loss.detach())})
        if (step + 1) % 32 == 0:
            window = losses[-32:]
            print("Step", step + 1, {key: round(sum(row[key] for row in window) / len(window), 6)
                                      for key in ("kl", "nll", "total")}, flush=True)
    candidate.requires_grad_(False).eval()
    return losses


def main(output, ceval, layer_index, steps, learning_rate, nll_weight, memory_weight):
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    if not 0 <= layer_index < 28:
        raise ValueError("Layer index is outside the DeepSeek 1.5B stack")
    protected = {
        SOURCE: sha(SOURCE),
        MODEL / "model.safetensors": sha(MODEL / "model.safetensors"),
        MODEL / "tokenizer.json": sha(MODEL / "tokenizer.json"),
        MODEL / "tokenizer_config.json": sha(MODEL / "tokenizer_config.json"),
    }
    started = time.perf_counter()
    torch.manual_seed(SEED)
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed()
    decoder, organism, _ = load_integrated(SOURCE, base, MODEL, individual_device="cpu")
    decoder.eval().requires_grad_(False)
    native = decoder.base.model.layers[layer_index]
    if hasattr(native, "layer") and native.__class__.__name__ == "_MemoryDecoderLayer":
        native = native.layer
    if native.__class__.__name__ != "SPORAPretrainedBlock":
        raise ValueError("The source layer is not a compatible pretrained block")
    position_limit = min(getattr(layer, "max_length", base.config.max_position_embeddings)
                         for layer in decoder.base.model.layers)
    candidate = SPORALayerReplacement(base.config.hidden_size, base.config.num_attention_heads,
                                      position_limit, layer_idx=layer_index).to("cuda")
    questions = list(ceval_questions(ceval, tokenizer))
    baseline = evaluate(decoder, tokenizer, ceval, position_limit, organism)
    set_layer(decoder, layer_index, native)
    dialogues = dialogue_cases(tokenizer)
    prose = plain_cases(tokenizer)
    replay = paired_targets(decoder, tokenizer, organism)
    language, memory = cache_targets(decoder, tokenizer, dialogues, prose, replay)
    if not language or not memory:
        raise ValueError("The distillation curriculum is empty")
    set_layer(decoder, layer_index, candidate)
    initial = evaluate(decoder, tokenizer, ceval, position_limit, organism)
    losses = train(decoder, candidate, language, memory, steps, learning_rate, nll_weight, memory_weight)
    trained = evaluate(decoder, tokenizer, ceval, position_limit, organism)
    candidate_path = output / f"layer-{layer_index}.pt"
    atomic_save({
        "format": "spora-qwen-compatible-single-layer-candidate-v1",
        "source_checkpoint": str(SOURCE),
        "base_model": str(MODEL),
        "layer": layer_index,
        "width": base.config.hidden_size,
        "heads": base.config.num_attention_heads,
        "max_length": position_limit,
        "state": {name: value.detach().cpu() for name, value in candidate.state_dict().items()},
    }, candidate_path)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError("Protected source changed during distillation")
    write(output / "result.json", {
        "format": "spora-qwen-compatible-single-layer-distillation-v1",
        "source_checkpoint": str(SOURCE),
        "layer": layer_index,
        "steps": steps,
        "learning_rate": learning_rate,
        "nll_weight": nll_weight,
        "memory_weight": memory_weight,
        "position_limit": position_limit,
        "dialogue_sequences": len(dialogues),
        "prose_sequences": len(prose),
        "memory_sequences": len(memory),
        "language_tokens": sum(len(row[1]) for row in language),
        "memory_tokens": sum(len(row[1]) for row in memory),
        "candidate_sha256": sha(candidate_path),
        "baseline": baseline,
        "initial_random_candidate": initial,
        "trained": trained,
        "losses": losses,
        "sources": {str(path): digest for path, digest in protected.items()},
        "seconds": time.perf_counter() - started,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    })
    print("Baseline", baseline["summary"], flush=True)
    print("Initial", initial["summary"], flush=True)
    print("Trained", trained["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ceval", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--nll-weight", type=float, default=.25)
    parser.add_argument("--memory-weight", type=float, default=1.)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0 or args.nll_weight < 0 or args.memory_weight < 0:
        parser.error("Steps, learning rate and loss weights are invalid")
    if not args.ceval.is_dir():
        parser.error("C-Eval directory does not exist")
    main(args.output, args.ceval, args.layer, args.steps, args.learning_rate,
         args.nll_weight, args.memory_weight)
