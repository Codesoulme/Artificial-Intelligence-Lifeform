"""Test whether confirmation follows the user's turn in matched CrossWOZ cases."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_ocnli_backbones import (
    FILES, LABELS, MODEL, SEEDS, AutoTokenizer, compress_dimension, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json


SUPPORT, UNKNOWN = LABELS[0], LABELS[2]
VERDICTS = ('支持', '明确反对', '证据不足')
CODES = ('A', 'B', 'C')
ALIASES = {'北京杜莎夫人蜡像馆': '蜡像馆'}


def display(turn):
    speaker = {'usr': '用户', 'sys': '助手'}[turn['role']]
    return f'{speaker}：{turn["content"]}'


def cases(review, dialogues):
    originals = review['rows']
    companions = defaultdict(list)
    for row in originals:
        companions[row['dialogue'], row['turn']].append(row)
    result = []
    for index, row in enumerate(originals):
        messages = dialogues[row['dialogue']]['messages']
        turn = row['turn']
        if messages[turn]['role'] != 'usr' or row['evidence'][-1] != turn:
            raise ValueError('Review no longer points at the current user turn')
        local = [display(messages[i]) for i in row['evidence']]
        if any(i > turn for i in row['evidence']):
            raise ValueError('Review used a future turn')
        full = [display(msg) for msg in messages[:turn + 1]]
        metadata = dict(index=index, dialogue=row['dialogue'], candidate=row['candidate'],
                        hypothesis=row['hypothesis'], review_status=row['review_status'])
        result += [dict(**metadata, condition='actual_full', label=row['label'], evidence='\n'.join(full)),
                   dict(**metadata, condition='actual_local', label=row['label'], evidence='\n'.join(local)),
                   dict(**metadata, condition='without_user', label=UNKNOWN, evidence='\n'.join(local[:-1])),
                   dict(**metadata, condition='claim_only', label=UNKNOWN, evidence='')]
        alternatives = companions[row['dialogue'], turn]
        if len(alternatives) != 2 or row['task'] != 'explicit_choice':
            continue
        chosen = next(candidate['candidate'] for candidate in alternatives if candidate['label'] == SUPPORT)
        other = next(candidate['candidate'] for candidate in alternatives if candidate['label'] == UNKNOWN)
        original = messages[turn]['content']
        alias = ALIASES.get(chosen, chosen)
        if original.count(alias) != 1 or other in original:
            raise ValueError('Cannot isolate the choice mention')
        switched = display(dict(role='usr', content=original.replace(alias, other, 1)))
        new_label = SUPPORT if row['candidate'] == other else UNKNOWN
        result += [dict(**metadata, condition='switched_full', label=new_label, evidence='\n'.join([*full[:-1], switched])),
                   dict(**metadata, condition='switched_local', label=new_label, evidence='\n'.join([*local[:-1], switched]))]
    return result


@torch.inference_mode()
def capture(base, tokenizer, rows, layout):
    columns = compress_dimension(base.config.hidden_size).to(base.device)
    code_ids = [tokenizer.encode(code, add_special_tokens=False) for code in CODES]
    if any(len(indices) != 1 for indices in code_ids) or len({indices[0] for indices in code_ids}) != len(CODES):
        raise ValueError('Readout requires distinct single-token response codes')
    projection = base.lm_head.weight[[indices[0] for indices in code_ids]].to(device=base.device).float()
    cache, frozen, native = {}, [], []
    orders = [(start, (start + 1) % 3, (start + 2) % 3) for start in range(3)]
    for index, row in enumerate(rows, 1):
        claim = f'假设：{row["hypothesis"]}\n关系：'
        view = f'原句：{row["evidence"]}\n{claim}' if row['evidence'] else claim
        key = (row['evidence'], row['hypothesis'])
        if key not in cache:
            def last(prompt):
                tokens = tokenizer.encode(prompt, add_special_tokens=False, return_tensors='pt').to(base.device)
                return base.model(input_ids=tokens, use_cache=True).last_hidden_state[0, -1].float()

            vector = F.normalize(last(view).index_select(0, columns), dim=-1).cpu()
            options = []
            evidence = row['evidence'] or '（无对话证据）'
            for order in orders:
                choices = '、'.join(f'{code}={VERDICTS[verdict]}' for code, verdict in zip(CODES, order, strict=True))
                prompt = (f'根据对话判断假设是否得到用户这轮发言的支持。仅问询或未明确表态属于证据不足。\n'
                          f'{evidence}\n假设：{row["hypothesis"]}\n{choices}。只写一个选项代号。\n答案：')
                logits = F.linear(last(prompt), projection).softmax(-1)
                options.append(logits[[order.index(label) for label in range(3)]].cpu())
            cache[key] = vector, torch.stack(options)
        vector, scores = cache[key]
        frozen.append(vector)
        native.append(scores)
        if index % 26 == 0:
            print(f'{layout}: {index}/{len(rows)} conditions', flush=True)
    return torch.stack(frozen), torch.stack(native)


def read_heads(path, reference, backbone, features, rows):
    outputs = {}
    for seed in SEEDS:
        estimates = torch.empty((len(rows), len(LABELS)))
        for view in ('whole', 'claim_only'):
            weight = path / f'{seed}-{view}-{backbone}.pt'
            expected = reference['arms'][str(seed)][view][f'{backbone}_on_{backbone}']['head_sha256']
            if sha(weight) != expected:
                raise ValueError('Saved OCNLI readout changed')
            head = nn.Linear(features.shape[-1], len(LABELS))
            head.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True))
            mask = torch.tensor([(row['condition'] == 'claim_only') == (view == 'claim_only') for row in rows])
            with torch.inference_mode():
                estimates[mask] = head(features[mask] * features.shape[-1] ** .5).softmax(-1)
        outputs[str(seed)] = estimates
    return outputs


def evaluate(rows, estimates):
    predictions, conditions, by_dialogue = [], {}, defaultdict(dict)
    for row, values in zip(rows, estimates.tolist(), strict=True):
        best = max(range(len(LABELS)), key=values.__getitem__)
        picked = LABELS[best]
        predictions.append(dict(predicted=picked, probabilities=values))
        if row['review_status'] != 'provisional':
            continue
        tag = row['condition']
        cell = conditions.setdefault(tag, Counter())
        cell.update(total=1, correct=picked == row['label'], positive=row['label'] == SUPPORT,
                    false_support=picked == SUPPORT and row['label'] != SUPPORT,
                    correct_support=picked == SUPPORT and row['label'] == SUPPORT)
        by_dialogue[row['dialogue']][row['candidate'], tag] = (row['label'], picked, values[0])
    pairs = {}
    for scope in ('full', 'local'):
        details = []
        for dialogue, entries in by_dialogue.items():
            candidates = [candidate for candidate, condition in entries if condition == f'switched_{scope}']
            if not candidates:
                continue
            original = [entries[c, f'actual_{scope}'] for c in candidates]
            changed = [entries[c, f'switched_{scope}'] for c in candidates]
            before = next(index for index, (label, _, _) in enumerate(original) if label == SUPPORT)
            after = 1 - before
            rank_flip = original[before][2] > original[after][2] and changed[after][2] > changed[before][2]
            both_move = original[before][2] > changed[before][2] and changed[after][2] > original[after][2]
            exact = all(gold == decided for gold, decided, _ in [*original, *changed])
            details.append(dict(dialogue=dialogue, rank_flip=rank_flip, both_move=both_move, exact=exact))
        pairs[scope] = dict(total=len(details), rank_flip=sum(row['rank_flip'] for row in details),
                            both_move=sum(row['both_move'] for row in details), exact=sum(row['exact'] for row in details),
                            details=details)
    return dict(conditions=conditions, pairs=pairs, predictions=predictions)


def main(args):
    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    review = json.loads(args.review.read_text(encoding='utf-8-sig'))
    dialogues_path = Path(review['source'])
    with ZipFile(dialogues_path) as archive:
        dialogues = json.loads(archive.read('val.json'))
    weights = (args.checkpoint, *(MODEL / name for name in FILES),
               *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    reference = args.reference / 'result.json'
    head_files = tuple(args.reference / f'{seed}-{view}-{layout}.pt' for seed in SEEDS
                       for view in ('whole', 'claim_only') for layout in ('parent', 'recurrent'))
    sources = {path: sha(path) for path in (*weights, *head_files, args.review, dialogues_path, reference, Path(__file__))}
    if sources[dialogues_path] != review['source_sha256']:
        raise ValueError('CrossWOZ source differs from the review')
    previous = json.loads(reference.read_text(encoding='utf-8'))
    known = {Path(path).resolve(): digest for path, digest in previous['sources'].items()}
    if any(known.get(path.resolve()) != sources[path] for path in weights):
        raise ValueError('Model differs from the OCNLI comparison')
    rows = cases(review, dialogues)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != previous['individual_sha256']:
        raise ValueError('Original individual does not match the reference')
    layers = load_recurrent_replacements(decoder, args.layers, sources[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    torch.cuda.reset_peak_memory_stats()
    outcomes = {}
    for layout in ('parent', 'recurrent'):
        with using(layers, layout):
            features, native = capture(base, tokenizer, rows, layout)
        fixed = read_heads(args.reference, previous, layout, features, rows)
        outcomes[layout] = dict(fixed={seed: evaluate(rows, values) for seed, values in fixed.items()},
                                native=evaluate(rows, native.mean(dim=1)),
                                native_vote_disagreement=int((native.argmax(-1) != native.argmax(-1)[:, :1]).any(-1).sum()))
        print(layout, outcomes[layout]['native']['conditions'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(path) != digest for path, digest in sources.items()):
        raise ValueError('A source or original individual changed')
    args.output.mkdir(parents=True)
    rows = [{key: value for key, value in row.items() if key not in {'evidence', 'hypothesis', 'candidate'}} for row in rows]
    store_json(args.output / 'result.json', dict(rows=rows, outcomes=outcomes, individual_sha256=identity,
               sources={str(path): digest for path, digest in sources.items()}, seconds=perf_counter()-started,
               peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    main(parser.parse_args())
