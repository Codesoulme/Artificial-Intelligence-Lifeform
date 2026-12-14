"""Use annotated older references and original noncommittal replies as two separate gates."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_natural_confirmation_acts import ACTS, examples, utterance
from scripts.audit_spora_ocnli_backbones import (
    FILES, MODEL, SEEDS, AutoTokenizer, compress_dimension, frozen_digest, load_full_streamed,
    load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.audit_spora_risawoz_updates import DATA_MEMBER, SOURCE_HASHES, compact, coref_index
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save


UNCOMMITTED = 'uncommitted'
LABELS = (*ACTS, UNCOMMITTED)
UNDECIDED = {
    'train': ((11, 8), (15, 6), (35, 8), (47, 10), (70, 8), (175, 13), (182, 8), (219, 6), (310, 8), (394, 13), (400, 6), (441, 6)),
    'dev': ((3, 8), (21, 8), (27, 6), (43, 6), (136, 8), (173, 13), (195, 8), (211, 8), (220, 13), (234, 13), (269, 8), (291, 8)),
}


def action_examples(bundle):
    rows = examples(bundle)
    for split, marks in UNDECIDED.items():
        records = [json.loads(line) for line in bundle.read(f'data/zh_{split}.txt').splitlines()]
        for line, turn in marks:
            if any(row['split'] == split and row['line'] == line for row in rows):
                raise ValueError('Act examples must use distinct dialogue groups')
            rows.append(dict(split=split, line=line, turn=turn, act=UNCOMMITTED,
                             user=utterance(records[line - 1]['conversation'][turn])))
    all_text = {}
    for row in rows:
        key = re.sub(r'[^\w]', '', row['user'])
        if key in all_text and all_text[key] != row['split']:
            raise ValueError(f'Identical act utterance across partitions: {row["split"]}/{row["line"]}')
        all_text[key] = row['split']
    return rows + [dict(split='contrast', line=None, turn=None, act=UNCOMMITTED, user='两个我都还没决定。')]


def reference_examples(source, annotations):
    with ZipFile(source) as bundle:
        dialogues = json.loads(bundle.read(DATA_MEMBER))
    transcripts = coref_index(annotations)
    found = {'older': [], 'recent': []}
    for dialogue in dialogues:
        turns, offset = [], 0
        for item in dialogue['dialogue']:
            for role in ('user', 'system'):
                text = compact(item[f'{role}_utterance'])
                turns.append((offset, offset + len(text), role, text))
                offset += len(text)
        transcript = ''.join(turn[-1] for turn in turns)
        matches = transcripts.get(transcript, ())
        if len(matches) != 1:
            continue
        past, mentions = [], matches[0][1]
        for index, (start, end, role, text) in enumerate(turns):
            spans = [(cluster, transcript[left:right]) for cluster, left, right, owner in mentions
                     if owner == role and start <= left < right <= end]
            if role == 'system':
                past.extend((index, cluster, surface) for cluster, surface in spans if 2 <= len(surface) <= 20
                            and not re.match(r'^(你|我|它|他|这|那|其|好|有|是|前面|刚才)', surface))
                continue
            for cluster, surface in spans:
                if not (len(surface) <= 10 and re.match(r'^(这|那|它|他|其|前面|刚才)', surface)):
                    continue
                targets = [item for item in past if item[1] == cluster and item[2] not in text]
                foils = [item for item in past if item[1] != cluster and item[2] not in text]
                if not targets or not foils:
                    continue
                true, foil = targets[-1], foils[-1]
                if true[0] == foil[0] or true[2] == foil[2] or index - true[0] < 3:
                    continue
                candidates = sorted((true, foil))
                cell = 'older' if candidates[0] == true else 'recent'
                found[cell].append(dict(dialogue=dialogue['dialogue_id'], turn=index // 2, group=cell, ref=surface,
                                        history=turns[:index+1], candidates=candidates, gold=candidates.index(true)))
    selected, groups = [], set()
    for cell, rows in found.items():
        ranked = sorted(rows, key=lambda row: sha256(f'{row["dialogue"]}/{row["turn"]}/{row["ref"]}'.encode()).hexdigest())
        for row in ranked:
            if row['dialogue'] in groups:
                continue
            groups.add(row['dialogue'])
            selected.append(row)
            if sum(item['group'] == cell for item in selected) == 14:
                break
    if Counter(row['group'] for row in selected) != {'older': 14, 'recent': 14}:
        raise ValueError('Insufficient disjoint annotated reference examples')
    return selected


def summary(rows, predictions):
    out = {}
    for row, decision in zip(rows, predictions, strict=True):
        for group in ('all', row['group']):
            count = out.setdefault(group, Counter())
            count.update(total=1, correct=decision == row['gold'])
    return out


@torch.inference_mode()
def capture(base, tokenizer, actions, refs):
    columns = compress_dimension(base.config.hidden_size).to(base.device)
    codes = [tokenizer.encode(text, add_special_tokens=False) for text in ('A', 'B')]
    if any(len(ids) != 1 for ids in codes) or codes[0] == codes[1]:
        raise ValueError('Choice codes must be distinct single tokens')
    classifier = base.lm_head.weight[[ids[0] for ids in codes]].to(base.device).float()

    def last(prompt):
        tokens = tokenizer.encode(prompt, add_special_tokens=False, return_tensors='pt').to(base.device)
        return base.model(input_ids=tokens, use_cache=True).last_hidden_state[0, -1].float()

    evidence = torch.stack([F.normalize(last(f'用户：{row["user"]}\n用户此轮的态度：').index_select(0, columns), dim=0).cpu()
                            for row in actions])
    records = {'names': [], 'source': []}
    for row in refs:
        history = '\n'.join(f'{"用户" if role == "user" else "助手"}：{text}' for _, _, role, text in row['history'])
        for mode in records:
            scores = []
            for order in ((0, 1), (1, 0)):
                opts = []
                for label, pick in zip(('A','B'), order, strict=True):
                    index, _, candidate = row['candidates'][pick]
                    text = candidate if mode == 'names' else f'{candidate}（原话：{row["history"][index][-1]}）'
                    opts.append(f'{label}={text}')
                menu = '\n'.join(opts)
                prompt = f'{history}\n最后一条用户发言里的「{row["ref"]}」指哪项？\n{menu}\n只写代号。\n答案：'
                values = F.linear(last(prompt), classifier).softmax(-1)
                scores.append(values[list(order)].cpu())
            records[mode].append(torch.stack(scores))
    return evidence, {name: torch.stack(items) for name, items in records.items()}


def fit(features, rows, seed):
    y = torch.tensor([LABELS.index(row['act']) for row in rows])
    training = torch.tensor([r['split'] == 'train' for r in rows])
    torch.manual_seed(seed)
    module = nn.Linear(features.shape[-1], len(LABELS))
    optimizer = torch.optim.AdamW(module.parameters(), lr=.012, weight_decay=.04)
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(module(features[training]), y[training]).backward()
        optimizer.step()
    return module


def action_score(rows, scores):
    picks = [LABELS[i] for i in scores.argmax(-1).tolist()]
    result = {}
    for row, pick in zip(rows, picks, strict=True):
        for group in ('all', row['act']):
            cell = result.setdefault(f'{row["split"]}/{group}', Counter())
            cell.update(total=1, correct=pick == row['act'], false_choose=pick == 'choose' and row['act'] != 'choose')
    return dict(summary=result, predictions=picks)


def main(args):
    start = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    prior_path = args.heads / 'result.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    heads = [args.heads / f'user-{seed}.pt' for seed in SEEDS]
    files = (*weights, *heads, args.durec, args.risa, args.coref, prior_path, Path(__file__))
    digests = {path: sha(path) for path in files}
    prior_hashes = {Path(path).resolve(): value for path, value in prior['sources'].items()}
    if (any(prior_hashes.get(path.resolve()) != digests[path] for path in (*weights, args.durec))
            or (digests[args.risa], digests[args.coref]) != SOURCE_HASHES[:2]):
        raise ValueError('Model or archives differ from the identified releases')
    with ZipFile(args.durec) as bundle:
        rows = action_examples(bundle)
    refs = reference_examples(args.risa, args.coref)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('Source individual differs from the previous action audit')
    layers = load_recurrent_replacements(decoder, args.layers, digests[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    with using(layers, 'recurrent'):
        evidence, scores = capture(base, tokenizer, rows, refs)
    args.output.mkdir(parents=True)
    vectors = evidence * evidence.shape[-1] ** .5
    action, references = {}, {'always_recent': summary(refs, [1] * len(refs))}
    for seed, path in zip(SEEDS, heads, strict=True):
        if digests[path] != prior['arms']['user'][str(seed)]['head_sha256']:
            raise ValueError('Source action head differs')
        old = nn.Linear(vectors.shape[-1], len(ACTS))
        old.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        module = fit(vectors, rows, seed)
        target = args.output / f'action-{seed}.pt'
        atomic_save(module.state_dict(), target)
        restored = nn.Linear(vectors.shape[-1], len(LABELS))
        restored.load_state_dict(torch.load(target, map_location='cpu', weights_only=True))
        with torch.inference_mode():
            results = restored(vectors)
            if not torch.equal(results, module(vectors)):
                raise ValueError('Reload changed action decisions')
            action[str(seed)] = dict(old=action_score(rows, old(vectors)), new=action_score(rows, results), sha256=sha(target))
        print(seed, action[str(seed)]['new']['summary']['dev/all'], flush=True)
    for name, values in scores.items():
        picks = values.mean(1).argmax(-1).tolist()
        references[name] = dict(summary=summary(refs, picks), predicted=picks, scores=values.tolist())
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != value for path, value in digests.items()):
        raise ValueError('A source or the original individual changed')
    act_keys, ref_keys = ('split','line','turn','act'), ('dialogue','turn','group','gold')
    store_json(args.output / 'result.json', dict(action=action, references=references,
               actions=[{key: row[key] for key in act_keys} for row in rows],
               reference_rows=[{key: row[key] for key in ref_keys} for row in refs],
               sources={str(path): value for path, value in digests.items()}, individual_sha256=identity,
               seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'durec', 'risa', 'coref', 'heads', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())
