"""Train a zero-initialized DeepSeek output adapter from reviewed Qwen free answers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from spora.research_lowrank_residual import ZeroInitLowRankLinear
from spora.numeric_policy import configure_cuda_reduction_precision
from spora.provenance import formation_facts, render_provenance_facts


BASE = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
PROMPT = render_provenance_facts(formation_facts())


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    by_scenario = {}
    for row in rows:
        by_scenario.setdefault(row['scenario'], []).append(row)
    return [
        sorted(values, key=lambda row: row['turn'])
        for _, values in sorted(by_scenario.items())
    ]


def render_prompt(tokenizer, history, question):
    messages = (
        [{'role': 'system', 'content': PROMPT}]
        if PROMPT
        else []
    )
    messages.extend(history)
    messages.append({'role': 'user', 'content': question})
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if isinstance(text, (list, tuple)):
        text = ''.join(text)
    if '<think>' in text and '</think>' not in text:
        text += '</think>\n\n'
    return text


def examples(rows, tokenizer):
    result = []
    for scenario in rows:
        history = []
        for row in scenario:
            prompt = render_prompt(
                tokenizer,
                history,
                row['question'],
            )
            prompt_ids = tokenizer(
                prompt,
                return_tensors='pt',
                add_special_tokens=False,
            )['input_ids'][0]
            answer_ids = tokenizer(
                row['answer'] + tokenizer.eos_token,
                return_tensors='pt',
                add_special_tokens=False,
            )['input_ids'][0]
            if len(prompt_ids) + len(answer_ids) <= 768:
                result.append({
                    'scenario': row['scenario'],
                    'turn': row['turn'],
                    'prompt_ids': prompt_ids,
                    'answer_ids': answer_ids,
                })
            history.extend([
                {'role': 'user', 'content': row['question']},
                {'role': 'assistant', 'content': row['answer']},
            ])
    return result


def batch_tensor(example, device):
    prompt_ids = example['prompt_ids']
    answer_ids = example['answer_ids']
    input_ids = torch.cat([prompt_ids, answer_ids]).unsqueeze(0).to(device)
    return input_ids, len(prompt_ids), answer_ids.to(device)


def target_loss(model, example, device):
    input_ids, prompt_length, target_ids = batch_tensor(example, device)
    with torch.autocast('cuda', dtype=torch.float16):
        logits = model(input_ids=input_ids, use_cache=False).logits
    selected = logits[0, prompt_length - 1:-1].float()
    return F.cross_entropy(selected, target_ids)


def generate(model, tokenizer, example, device, max_new_tokens=64):
    prompt = tokenizer.decode(
        example['prompt_ids'],
        skip_special_tokens=False,
    )
    inputs = tokenizer(
        prompt,
        return_tensors='pt',
        add_special_tokens=False,
    ).to(device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        output[0, inputs['input_ids'].shape[1]:],
        skip_special_tokens=True,
    ).strip()


def run(args):
    configure_cuda_reduction_precision()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    base_sha = file_sha(BASE / 'model.safetensors')
    data_sha = file_sha(args.teacher_rows)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
    )
    rows = load_rows(args.teacher_rows)
    samples = examples(rows, tokenizer)
    if len(samples) < 8:
        raise ValueError('Too few teacher examples')
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    model.requires_grad_(False)
    original_head = model.lm_head
    adapter = ZeroInitLowRankLinear(
        original_head,
        args.rank,
        parameter_dtype=torch.float32,
    )
    model.lm_head = adapter
    before = [
        float(target_loss(model, sample, 'cuda').detach())
        for sample in samples
    ]
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=args.lr,
        weight_decay=0,
    )
    order = list(range(len(samples)))
    random.Random(args.seed).shuffle(order)
    trace = []
    adapter.train()
    for step in range(args.steps):
        if step and step % len(order) == 0:
            random.Random(args.seed + step).shuffle(order)
        example = samples[order[step % len(order)]]
        loss = target_loss(model, example, 'cuda')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(
            adapter.parameters(),
            1.0,
            error_if_nonfinite=True,
        ))
        optimizer.step()
        trace.append({
            'step': step + 1,
            'loss': float(loss.detach()),
            'grad': grad,
        })
        if (step + 1) % 8 == 0:
            print(trace[-1], flush=True)
    adapter.eval()
    after = [
        float(target_loss(model, sample, 'cuda').detach())
        for sample in samples
    ]
    generated = [
        generate(model, tokenizer, sample, 'cuda')
        for sample in samples[:4]
    ]
    checkpoint = output / 'adapter.pt'
    torch.save({
        'format': 'spora-deepseek-free-output-adapter-v1',
        'rank': args.rank,
        'state': {
            key: value.detach().cpu()
            for key, value in adapter.state_dict().items()
            if key in {'down', 'up'}
        },
        'base_sha256': base_sha,
        'teacher_rows_sha256': data_sha,
        'prompt': PROMPT,
    }, checkpoint)
    result = {
        'format': 'spora-deepseek-free-output-adapter-result-v1',
        'steps': args.steps,
        'rank': args.rank,
        'lr': args.lr,
        'seed': args.seed,
        'examples': len(samples),
        'before_loss': sum(before) / len(before),
        'after_loss': sum(after) / len(after),
        'trace': trace,
        'generated_examples': generated,
        'adapter_sha256': file_sha(checkpoint),
        'base_sha256': base_sha,
        'teacher_rows_sha256': data_sha,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Qwen teacher answers are short single-pass development samples.',
            'Output-head adaptation does not retrain core reasoning.',
            'Loss reduction is not semantic approval.',
        ],
    }
    (output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'complete': True,
        'before_loss': result['before_loss'],
        'after_loss': result['after_loss'],
        'seconds': result['seconds'],
    }))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--teacher-rows',
        type=Path,
        default=ROOT / (
            'runs/research/free-backbone-compare-qwen-64-v2/'
            'responses.jsonl'
        ),
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=71391)
    options = parser.parse_args()
    if options.steps < 1 or options.rank < 1 or not 0 < options.lr <= 0.1:
        parser.error('steps, rank and learning rate are invalid')
    run(options)
