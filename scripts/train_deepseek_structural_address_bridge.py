"""Train a current-memory query-to-address bridge on the functional SPORA checkpoint."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F

from scripts.deepseek_learned_address import EXPANDED_PROMPTS, NOVEL_PROMPTS
from scripts.deepseek_pooled_address import (
    PooledAddress,
    extract,
    stats,
)
from scripts.deepseek_spora_runtime_chat import load_structural_free_chat
from scripts.open_base_addressed_alignment import HELD_PROMPTS
from spora.structural_entities import (
    ALIASES,
    ALIAS_PAIRS,
    ENTITY_SURFACES,
    KEYS as NAME_KEYS,
    NAMES,
)


NAME_TRAIN_PROMPTS = (
    '{name}当前的值是多少？',
    '请读取{name}现在保存的数值。',
    '{name}现在记录的饮品是什么？',
    '查一下{name}目前的饮品。',
)
NAME_HELD_PROMPTS = (
    '{name}此刻的值是什么？',
    '从记忆里取{name}当前饮品。',
)
NAME_NOVEL_PROMPTS = (
    '帮我看看{name}眼下记录了什么饮品。',
    '{name}最新保存的饮品名称是什么？',
)
ALIAS_TRAIN_PROMPTS = (
    '{name}现在记录的饮品是什么？',
    '请读取{name}当前保存的数值。',
)
ALIAS_HELD_PROMPTS = (
    '{name}此刻记录了什么饮品？',
    '{name}眼下对应哪一项？',
)
ALIAS_NOVEL_PROMPTS = (
    '帮我查一下{name}刚刚保存的内容。',
    '{name}现在对应的饮品名称是什么？',
)


DEFAULT_CHECKPOINT = (
    ROOT
    / 'runs/research/deepseek-spora-structural-functional-v1/integrated.pt'
)


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(selector, features, masks, labels, bases):
    result = stats(selector, features, masks, labels, bases)
    result.pop('predicted', None)
    result['site_accuracy'] = [
        correct / result['examples']
        for correct in result['site_correct']
    ]
    result['both_accuracy'] = result['both_correct'] / result['examples']
    return result


def run(args):
    if args.output.exists():
        raise FileExistsError('Preserve the previous structural bridge output')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device='cuda',
    )
    model = chat.base
    tokenizer = chat.tokenizer
    tokenizer.padding_side = 'right'
    organism = chat.organism
    keys = list(range(organism.config.key_count))
    if set(EXPANDED_PROMPTS) & (set(HELD_PROMPTS) | set(NOVEL_PROMPTS)):
        raise ValueError('Training and held question templates overlap')
    train_questions = [
        template.format(key=key)
        for key in keys
        for template in EXPANDED_PROMPTS
    ]
    held_questions = [
        template.format(key=key)
        for key in keys
        for template in HELD_PROMPTS
    ]
    novel_questions = [
        template.format(key=key)
        for key in keys
        for template in NOVEL_PROMPTS
    ]
    if args.include_names:
        train_questions += [
            template.format(name=name)
            for name in NAMES
            for template in NAME_TRAIN_PROMPTS
        ]
        train_questions += [
            template.format(name=alias)
            for alias, _ in ALIAS_PAIRS
            for template in ALIAS_TRAIN_PROMPTS
        ]
        held_questions += [
            template.format(name=name)
            for name in NAMES
            for template in NAME_HELD_PROMPTS
        ]
        held_questions += [
            template.format(name=alias)
            for alias, _ in ALIAS_PAIRS
            for template in ALIAS_HELD_PROMPTS
        ]
        novel_questions += [
            template.format(name=name)
            for name in NAMES
            for template in NAME_NOVEL_PROMPTS
        ]
        novel_questions += [
            template.format(name=alias)
            for alias, _ in ALIAS_PAIRS
            for template in ALIAS_NOVEL_PROMPTS
        ]
    train_labels = torch.tensor([
        key
        for key in keys
        for _ in EXPANDED_PROMPTS
    ])
    held_labels = torch.tensor([
        key
        for key in keys
        for _ in HELD_PROMPTS
    ])
    if args.include_names:
        train_labels = torch.cat((
            train_labels,
            torch.tensor([
                key
                for key in NAME_KEYS
                for _ in NAME_TRAIN_PROMPTS
            ]),
        ))
        train_labels = torch.cat((
            train_labels,
            torch.tensor([
                key
                for _, key in ALIAS_PAIRS
                for _ in ALIAS_TRAIN_PROMPTS
            ]),
        ))
        held_labels = torch.cat((
            held_labels,
            torch.tensor([
                key
                for key in NAME_KEYS
                for _ in NAME_HELD_PROMPTS
            ]),
        ))
        held_labels = torch.cat((
            held_labels,
            torch.tensor([
                key
                for _, key in ALIAS_PAIRS
                for _ in ALIAS_HELD_PROMPTS
            ]),
        ))
        novel_labels = torch.cat((
            torch.tensor([
                key
                for key in keys
                for _ in NOVEL_PROMPTS
            ]),
            torch.tensor([
                key
                for key in NAME_KEYS
                for _ in NAME_NOVEL_PROMPTS
            ]),
            torch.tensor([
                key
                for _, key in ALIAS_PAIRS
                for _ in ALIAS_NOVEL_PROMPTS
            ]),
        ))
    else:
        novel_labels = torch.tensor([
            key
            for key in keys
            for _ in NOVEL_PROMPTS
        ])
    if (
        len(train_labels) != len(train_questions)
        or len(held_labels) != len(held_questions)
        or len(novel_labels) != len(novel_questions)
    ):
        raise ValueError('Structural entity labels do not align')
    datasets = {}
    for name, questions in (
        ('train', train_questions),
        ('held', held_questions),
        ('novel', novel_questions),
    ):
        print(json.dumps({
            'stage': 'extract',
            'split': name,
            'questions': len(questions),
        }), flush=True)
        datasets[name] = extract(
            model,
            tokenizer,
            questions,
            batch_size=args.batch_size,
        )
    bases = [
        F.normalize(site.current_basis.to('cuda').float(), dim=-1)
        for site in organism.memories
    ]
    selector = PooledAddress(
        model.config.hidden_size,
        organism.config.memory_width,
    ).to('cuda')
    optimizer = torch.optim.AdamW(
        selector.parameters(),
        lr=args.learning_rate,
        weight_decay=0.,
    )
    train_features, train_masks = datasets['train']
    generator = torch.Generator().manual_seed(args.seed)
    trace = []
    for step in range(args.steps):
        indices = torch.randint(
            len(train_labels),
            (args.train_batch_size,),
            generator=generator,
        )
        addresses = selector(
            train_features[indices].to('cuda'),
            train_masks[indices].to('cuda'),
        )
        labels = train_labels[indices].to('cuda')
        loss = sum(
            F.cross_entropy(
                10 * addresses[site] @ bases[site].T,
                labels,
            )
            for site in range(2)
        ) / 2
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite structural address loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(
            selector.parameters(),
            1.,
            error_if_nonfinite=True,
        ))
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            entry = {
                'step': step + 1,
                'loss': float(loss.detach()),
                'gradient_norm': gradient_norm,
            }
            trace.append(entry)
            print(json.dumps(entry), flush=True)
    selector.eval()
    evaluations = {}
    for name, labels in (
        ('train', train_labels),
        ('held', held_labels),
        ('novel', novel_labels),
    ):
        features, masks = datasets[name]
        evaluations[name] = metrics(
            selector,
            features,
            masks,
            labels,
            bases,
        )
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError('Frozen structural base received gradients')
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = args.output / 'selector.pt'
    torch.save({
        'format': 'deepseek-spora-structural-question-address-v1',
        'selector': {
            key: value.detach().cpu()
            for key, value in selector.state_dict().items()
        },
        'base_sha256': file_sha(
            ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae/model.safetensors'
        ),
        'structural_checkpoint_sha256': file_sha(args.checkpoint),
        'memory_width': organism.config.memory_width,
        'key_count': organism.config.key_count,
        'hidden_indices': [6, 18],
        'memory_layers': list(chat.decoder.layer_indices),
        'current_only': True,
        'known_names': list(ENTITY_SURFACES) if args.include_names else [],
        'canonical_names': list(NAMES) if args.include_names else [],
        'known_aliases': (
            {name: list(aliases) for name, aliases in ALIASES.items()}
            if args.include_names
            else {}
        ),
    }, checkpoint_path)
    result = {
        'format': 'spora-deepseek-structural-address-bridge-v1',
        'structural_checkpoint': str(args.checkpoint),
        'structural_checkpoint_sha256': file_sha(args.checkpoint),
        'selector_sha256': file_sha(checkpoint_path),
        'steps': args.steps,
        'learning_rate': args.learning_rate,
        'seed': args.seed,
        'key_count': organism.config.key_count,
        'memory_width': organism.config.memory_width,
        'memory_layers': list(chat.decoder.layer_indices),
        'train_templates': list(EXPANDED_PROMPTS),
        'held_templates': list(HELD_PROMPTS),
        'novel_templates': list(NOVEL_PROMPTS),
        'include_names': args.include_names,
        'known_names': list(ENTITY_SURFACES) if args.include_names else [],
        'canonical_names': list(NAMES) if args.include_names else [],
        'known_aliases': (
            {name: list(aliases) for name, aliases in ALIASES.items()}
            if args.include_names
            else {}
        ),
        'name_train_templates': list(NAME_TRAIN_PROMPTS),
        'name_held_templates': list(NAME_HELD_PROMPTS),
        'name_novel_templates': list(NAME_NOVEL_PROMPTS),
        'alias_train_templates': list(ALIAS_TRAIN_PROMPTS),
        'alias_held_templates': list(ALIAS_HELD_PROMPTS),
        'alias_novel_templates': list(ALIAS_NOVEL_PROMPTS),
        'train_questions': len(train_questions),
        'held_questions': len(held_questions),
        'novel_questions': len(novel_questions),
        'evaluation': evaluations,
        'trace': trace,
        'seconds': time.perf_counter() - started,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'All finite entity-to-address mappings are explicitly supervised.',
            'The selector chooses the current memory address only.',
            'Address accuracy is not yet generated-answer correctness.',
            'The structural reader remains a separate downstream step.',
        ],
    }
    (args.output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'evaluation': {
            name: {
                'both_accuracy': value['both_accuracy'],
                'site_accuracy': value['site_accuracy'],
            }
            for name, value in evaluations.items()
        },
        'selector_sha256': result['selector_sha256'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--learning-rate', type=float, default=0.002)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--train-batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=71403)
    parser.add_argument('--include-names', action='store_true')
    args = parser.parse_args()
    if (
        args.steps < 1
        or not 0 < args.learning_rate <= 0.1
        or args.batch_size < 1
        or args.train_batch_size < 1
        or args.seed < 0
    ):
        parser.error('Structural bridge settings are invalid')
    run(args)
