"""Isolate event selection from role classification on paired Chinese records."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_fast_weight_lexical_write import compress_dimension
from scripts.audit_spora_role_admission import (
    DESCRIPTIONS, ITEMS, PEOPLE, POINTS, SEED, UNKNOWN, WIDTH, role_logits, train_head,
)
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, AutoTokenizer, frozen_digest, load_full_streamed, load_integrated_runtime, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_event_link import EventLinkHead
from spora.research_recurrent_decode import load_recurrent_replacements


EVENTS = {
    'train': ('松涛活动', '紫藤活动', '兰汀活动'),
    'calibration': ('云梭活动', '清荷活动', '晴枝活动'),
    'held': ('燕渡活动', '柳浦活动', '琼杉活动'),
}
ROLE_PAIRS = ((0, 1), (1, 0), (None, 1), (0, None))
MISSING = ('denied', 'unassigned')


def passage(split, event, time, value, roles, role, missing):
    timeline = {'train': ('上场', '本场'), 'calibration': ('前次', '本次'), 'held': ('前一场', '这一场')}
    when = timeline[split][time]
    if role is not None:
        line = {'train': f'已确认「{value}」的用途是{roles[role]}。',
                'calibration': f'登记「{value}」并核准安排：{roles[role]}。',
                'held': f'最终批复里，「{value}」这一项要{roles[role]}。'}[split]
    elif missing == 'denied':
        line = {'train': f'禁止「{value}」用于{roles[time]}，暂无其他用途。',
                'calibration': f'关于「{value}」{roles[time]}的提议已被撤回。',
                'held': f'负责人否决了「{value}」{roles[time]}的建议，替代安排还没定。'}[split]
    else:
        line = {'train': f'只把「{value}」记入清单，用途待定。',
                'calibration': f'有「{value}」这一项，用途那栏留空。',
                'held': f'原表只录进了「{value}」这个名字，具体怎么用还要商量。'}[split]
    return f'{when}的{event}：{line}'


def examples():
    rows = []
    for family, values in enumerate((POINTS, PEOPLE, ITEMS)):
        for index, value in enumerate(values):
            split = 'train' if index < 6 else ('calibration' if index < 8 else 'held')
            events = EVENTS[split]
            roles = DESCRIPTIONS[split][family]
            for variant, pair in enumerate(ROLE_PAIRS):
                order = ((index + variant) % 2, (index + variant + 1) % 2)
                missing = MISSING[(index + variant // 2) % 2]
                passages = [passage(split, events[i], i, value, roles, pair[i], missing) for i in order]
                for event in range(3):
                    temporal = event < 2 and (index + variant // 2) % 2 == 1
                    if temporal:
                        target = ('较早举行的那场', '最近举行的那场')[event]
                    else:
                        target = events[event]
                    question = f'只判断{target}的安排，记录中的「{value}」已经确定用来做什么？'
                    source = order.index(event) if event in order else None
                    gold = pair[event] if source is not None else None
                    rows.append(dict(split=split, family=family, index=index, variant=variant, value=value,
                                     kind=missing if source is not None and gold is None else 'paired' if gold is not None else 'missing_event',
                                     query_type='time' if temporal else 'named', event=events[event], question=question,
                                     passages=passages, passage_events=[events[i] for i in order], source=source, gold=gold))
    return rows


@torch.inference_mode()
def features(model, tokenizer, rows):
    columns = compress_dimension(model.config.hidden_size).to(model.device)
    result = {'full': [], 'spans': [], 'isolated': []}
    for i, row in enumerate(rows, 1):
        pieces = [*row['passages'], row['question']]
        ids = [tokenizer.encode(piece + ('\n' if j < 2 else ''), add_special_tokens=False)
               for j, piece in enumerate(pieces)]
        all_ids = (ids[0] + ids[1] + ids[2], ids[0] + ids[2], ids[1] + ids[2])
        readings = [model.model(input_ids=torch.tensor([seq], device=model.device), use_cache=True)
                    .last_hidden_state[0].index_select(-1, columns).float() for seq in all_ids]
        both, left, right = readings
        result['full'].append(F.normalize(both[-1], dim=-1).cpu())
        result['spans'].append(F.normalize(torch.stack((both[:len(ids[0])].mean(0),
                                                       both[len(ids[0]):len(ids[0]) + len(ids[1])].mean(0))), dim=-1).cpu())
        result['isolated'].append(F.normalize(torch.stack((left[-1], right[-1])), dim=-1).cpu())
        if i % 72 == 0:
            print(f'Read {i}/{len(rows)} paired records', flush=True)
    return {name: torch.stack(values) for name, values in result.items()}


class SourceReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, 32)
        self.key = nn.Linear(WIDTH, 32)
        self.abstain = nn.Linear(32, 1)

    def forward(self, queries, passages):
        query = self.query(queries * WIDTH ** .5)
        keys = self.key(passages * WIDTH ** .5)
        present = torch.ones_like(passages[..., 0], dtype=torch.bool)
        return EventLinkHead.point(keys, present, query, self.abstain)[1]


def train_source(evidence, rows):
    queries, spans = evidence['full'], evidence['spans']
    labels = torch.tensor([0 if row['source'] is None else row['source'] + 1 for row in rows])
    train = torch.tensor([row['split'] == 'train' for row in rows])
    torch.manual_seed(SEED)
    reader = SourceReader()
    opt = torch.optim.AdamW(reader.parameters(), lr=.006, weight_decay=.04)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(reader(queries[train], spans[train]), labels[train])
        loss.backward()
        opt.step()
    return reader


def view(tensors, sources):
    rows = torch.arange(len(sources))
    indices = torch.tensor([0 if source is None else source for source in sources])
    has_source = torch.tensor([source is not None for source in sources])
    return tensors[rows, indices] * has_source[:, None]


def role_scores(weights, features, sources, rows, threshold):
    logits = F.linear(features.float() * WIDTH ** .5, weights['weight'], weights['bias'])
    probability = torch.cat((role_logits(logits, rows), logits[:, UNKNOWN, None]), dim=-1).softmax(-1)
    strengths, roles = probability[:, :2].max(dim=-1)
    picked = [int(role) if source is not None and strength > none else None
              for role, strength, none, source in zip(roles, strengths, probability[:, 2], sources, strict=True)]
    return [role if strength > threshold else None for role, strength in zip(picked, strengths.tolist(), strict=True)]


def score_pipeline(rows, sources, roles):
    groups, details = {}, []
    for row, source, role in zip(rows, sources, roles, strict=True):
        correct_source = source == row['source']
        correct_role = role == row['gold']
        for name in ('all', row['query_type'], row['kind']):
            group = groups.setdefault(f'{row["split"]}/{name}', Counter())
            group.update(total=1, positive=row['gold'] is not None, source_correct=correct_source,
                         wrong_event=source is not None and not correct_source,
                         missed_event=source is None and row['source'] is not None,
                         role_correct=correct_role, correct_accept=role is not None and correct_role,
                         grounded_accept=role is not None and correct_role and correct_source,
                         wrong_accept=role is not None and not correct_role,
                         unsupported_accept=role is not None and row['gold'] is None)
        details.append(dict(source=source, role=role))
    return dict(summary=groups, details=details)


def main(args):
    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    inputs = (Path(__file__), Path(__file__).with_name('audit_spora_role_admission.py'),
              Path(__file__).parents[1] / 'spora/research_event_link.py', args.reference, args.checkpoint,
              *(MODEL / name for name in FILES), *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    source_hashes = {path: sha(path) for path in inputs}
    prior = json.loads(args.reference.read_text(encoding='utf-8'))
    prior_hashes = {Path(path).resolve(): digest for path, digest in prior['sources'].items()}
    if any(prior_hashes.get(path.resolve()) != source_hashes[path] for path in inputs[4:]):
        raise ValueError('A base or recurrent checkpoint differs from the role-admission audit')
    rows = examples()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('The loaded individual differs from the role-admission audit')
    replacements = load_recurrent_replacements(decoder, args.layers, source_hashes[args.checkpoint])
    if tuple(replacements) != (19, 22):
        raise ValueError('Expected the current two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(replacements, 'recurrent'):
        observed = features(base, tokenizer, rows)

    args.output.mkdir(parents=True)
    atomic_save(observed, args.output / 'features.pt')
    reader = train_source(observed, rows)
    atomic_save(reader.state_dict(), args.output / 'source-reader.pt')
    original = reader(observed['full'], observed['spans']).detach()
    reader.load_state_dict(torch.load(args.output / 'source-reader.pt', weights_only=True, map_location='cpu'))
    with torch.inference_mode():
        restored = reader(observed['full'], observed['spans'])
        if not torch.equal(original, restored):
            raise ValueError('Source-reader reload changed predictions')
    automatic = [choice - 1 if choice else None for choice in restored.argmax(-1).tolist()]
    oracle = [row['source'] for row in rows]
    isolated = view(observed['isolated'], oracle)
    baseline, _ = train_head(observed['full'], rows, factored=False)
    local_control, role_head = train_head(isolated, rows, factored=False)
    threshold = local_control['threshold']
    modes = {'oracle': oracle, 'automatic': automatic, 'last_passage': [1] * len(rows)}
    arms = {name: score_pipeline(rows, picks, role_scores(role_head, view(observed['isolated'], picks), picks, rows, threshold))
            for name, picks in modes.items()}
    atomic_save(role_head, args.output / 'role-reader.pt')
    for name, arm in arms.items():
        print(name, arm['summary']['held/all'], flush=True)
    if (identity != frozen_digest(runtime.organism, runtime.state)
            or any(sha(path) != digest for path, digest in source_hashes.items())):
        raise ValueError('An input or original individual changed')
    store_json(args.output / 'result.json', dict(rows=rows, baseline=baseline, arms=arms, threshold=threshold,
               sources={str(path): digest for path, digest in source_hashes.items()}, individual_sha256=identity,
               artifacts={name: sha(args.output / name) for name in ('features.pt', 'source-reader.pt', 'role-reader.pt')},
               seconds=perf_counter()-started, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    main(parser.parse_args())
