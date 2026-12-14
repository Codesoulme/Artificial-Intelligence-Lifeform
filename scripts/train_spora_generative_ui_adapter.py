"""Train an isolated output-head candidate for short SPORA UI IR replies."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from spora.free_adapter import FORMAT_V1, load_free_adapter_bundle
from spora.generative_ui_protocol import FORMAT, extract_generative_ui
from spora.research_lowrank_residual import ZeroInitLowRankLinear


SEED = 51943
PROMPT_SUFFIX = (
    '\n\n[SPORA_UI_CONTRACT]\n'
    '需要可操作界面时，只输出一个 spora-ui 代码块。'
    f'块内必须是 {FORMAT} JSON，只用 text、button、col，动作只用 submit。'
    '普通问题用文字回答，不要输出 HTML。'
)


def ui_answer(title, first, second):
    payload = {
        'format': FORMAT,
        'root': {
            'id': 'root',
            'type': 'col',
            'props': {'gap': 1},
            'children': [
                {'id': 'prompt', 'type': 'text', 'props': {'text': title}},
                {
                    'id': 'first',
                    'type': 'button',
                    'props': {'label': first},
                    'actions': [{
                        'id': 'first-action', 'kind': 'submit', 'label': first,
                        'payload': {'choice': first},
                    }],
                },
                {
                    'id': 'second',
                    'type': 'button',
                    'props': {'label': second},
                    'actions': [{
                        'id': 'second-action', 'kind': 'submit', 'label': second,
                        'payload': {'choice': second},
                    }],
                },
            ],
        },
    }
    return '```spora-ui\n' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + '\n```'


def cases():
    train = (
        ('选择继续或暂停。', '继续', '暂停'),
        ('选择北厅或西厅。', '北厅', '西厅'),
        ('选择红色或蓝色。', '红色', '蓝色'),
        ('选择今天或明天。', '今天', '明天'),
        ('选择阅读或散步。', '阅读', '散步'),
        ('选择保留或删除。', '保留', '删除'),
    )
    held = (
        ('选择上午或下午。', '上午', '下午'),
        ('选择纸质或电子版。', '纸质', '电子版'),
        ('选择安静或热闹。', '安静', '热闹'),
    )
    ordinary = (
        ('7 加 5 等于多少？只回答结果。', '12'),
        ('把数字 3、1、2 从小到大排列，只给结果。', '1、2、3'),
        ('如果不知道今天星期几，就直接说不知道。', '不知道'),
    )
    return {
        'train_ui': [
            {'id': f'train-ui-{index}', 'question': question,
             'answer': ui_answer(f'请选择：{question}', first, second), 'expects_ui': True}
            for index, (question, first, second) in enumerate(train, 1)
        ],
        'held_ui': [
            {'id': f'held-ui-{index}', 'question': question,
             'answer': ui_answer(f'请选择：{question}', first, second), 'expects_ui': True}
            for index, (question, first, second) in enumerate(held, 1)
        ],
        'ordinary': [
            {'id': f'ordinary-{index}', 'question': question,
             'answer': answer, 'expects_ui': False}
            for index, (question, answer) in enumerate(ordinary, 1)
        ],
    }


def digest_rows(groups):
    encoded = json.dumps(groups, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def encode_examples(tokenizer, rows):
    encoded = []
    for row in rows:
        prompt = closed_think_inputs(tokenizer, row['question'] + PROMPT_SUFFIX, 'cpu')
        target = tokenizer(row['answer'] + tokenizer.eos_token,
                           return_tensors='pt', add_special_tokens=False)['input_ids'][0]
        encoded.append({
            'id': row['id'],
            'prompt_ids': prompt['input_ids'][0],
            'answer_ids': target,
        })
    return encoded


def loss_for(model, example, device):
    prompt_ids = example['prompt_ids'].to(device)
    answer_ids = example['answer_ids'].to(device)
    input_ids = torch.cat((prompt_ids, answer_ids)).unsqueeze(0)
    with torch.autocast('cuda', dtype=torch.float16):
        logits = model(input_ids=input_ids, use_cache=False).logits
    selected = logits[0, prompt_ids.numel() - 1:-1].float()
    return F.cross_entropy(selected, answer_ids)


@torch.inference_mode()
def generate(model, tokenizer, row, max_new_tokens):
    prompt = closed_think_inputs(tokenizer, row['question'] + PROMPT_SUFFIX, 'cuda')
    output = model.generate(
        **prompt,
        use_cache=True,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0, prompt['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def inspect(row, raw):
    parts = extract_generative_ui(raw)
    return {
        'id': row['id'],
        'expects_ui': row['expects_ui'],
        'raw': raw,
        'ui_valid': parts.spec is not None,
        'ui_error': parts.error,
        'text': parts.text,
    }


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Base model digest mismatch')
    groups = cases()
    data_sha = digest_rows(groups)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    model.requires_grad_(False)
    adapter = ZeroInitLowRankLinear(model.lm_head, args.rank, parameter_dtype=torch.float32)
    model.lm_head = adapter
    train_rows = groups['train_ui']
    examples = encode_examples(tokenizer, train_rows)
    before = [float(loss_for(model, example, 'cuda')) for example in examples]
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.)
    order = list(range(len(examples)))
    trace = []
    started = perf_counter()
    adapter.train()
    for step in range(args.steps):
        if step and step % len(order) == 0:
            random.Random(SEED + step).shuffle(order)
        loss = loss_for(model, examples[order[step % len(order)]], 'cuda')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True))
        optimizer.step()
        trace.append({'step': step + 1, 'loss': float(loss.detach()), 'gradient': gradient})
        if (step + 1) % 16 == 0:
            print(trace[-1], flush=True)
    adapter.eval()
    after = [float(loss_for(model, example, 'cuda')) for example in examples]
    evaluation_rows = []
    for group in ('train_ui', 'held_ui', 'ordinary'):
        for row in groups[group]:
            evaluation_rows.append({**inspect(row, generate(model, tokenizer, row, args.max_new_tokens)), 'group': group})
    checkpoint = args.output / 'adapter.pt'
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({
        'format': FORMAT_V1,
        'rank': args.rank,
        'state': {'down': adapter.down.detach().cpu(), 'up': adapter.up.detach().cpu()},
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'training_data_sha256': data_sha,
        'prompt_suffix': PROMPT_SUFFIX,
    }, checkpoint)
    del model, adapter
    torch.cuda.empty_cache()
    reloaded = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    reloaded.requires_grad_(False)
    bundle = load_free_adapter_bundle(reloaded, checkpoint, expected_base_sha256=WEIGHT_SHA)
    reloaded.lm_head = bundle['output_head']
    reload_rows = [
        {'id': row['id'], 'same': generate(reloaded, tokenizer, row, args.max_new_tokens) == next(
            item['raw'] for item in evaluation_rows if item['id'] == row['id'])}
        for group in ('held_ui', 'ordinary')
        for row in groups[group]
    ]
    result = {
        'format': 'spora-deepseek-generative-ui-output-adapter-result-v1',
        'base_sha256': sha(MODEL / 'model.safetensors'),
        'training_data_sha256': data_sha,
        'rank': args.rank,
        'steps': args.steps,
        'lr': args.lr,
        'before_loss': sum(before) / len(before),
        'after_loss': sum(after) / len(after),
        'trace': trace,
        'rows': evaluation_rows,
        'reload_rows': reload_rows,
        'adapter_sha256': sha(checkpoint),
        'seconds': perf_counter() - started,
        'published': False,
        'limitations': [
            'The candidate trains only the output head and does not prove core UI planning.',
            'Training examples are synthetic and isolated from real experience.',
            'No default runtime entry uses this checkpoint.',
        ],
    }
    with (args.output / 'result.json').open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps({
        'complete': True,
        'before_loss': result['before_loss'],
        'after_loss': result['after_loss'],
        'ui_valid': sum(row['ui_valid'] for row in evaluation_rows if row['expects_ui']),
        'ui_expected': sum(row['expects_ui'] for row in evaluation_rows),
        'seconds': result['seconds'],
    }, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--max-new-tokens', type=int, default=192)
    options = parser.parse_args()
    if options.steps < 1 or options.rank < 1 or not 0 < options.lr <= .1:
        parser.error('Invalid training settings')
    run(options)
