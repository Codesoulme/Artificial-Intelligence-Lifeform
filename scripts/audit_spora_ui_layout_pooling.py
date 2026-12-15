"""Compare request pooling with the same old and new training examples."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_layout_pairs as audit


pilot = audit.pilot
capture = audit.capture


def pool(states, mask):
    if (states.shape[:2] != mask.shape or mask.dtype != torch.bool or not mask.any(1).all()
            or not torch.isfinite(states).all()):
        raise ValueError('Invalid request states')
    states = states.float()
    weights = mask.cumsum(1) * mask
    return {name: (states * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True)
            for name, w in [('mean', mask), ('weighted', weights)]}


def extract(rows):
    from scripts.deepseek_local_baseline import MODEL
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    features = {}
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = [torch.tensor(tokenizer.encode(r['question'], add_special_tokens=False))
                     for r in rows[start:start+8]]
            ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True).cuda()
            lengths = torch.tensor([len(v) for v in batch], device='cuda')
            mask = torch.arange(ids.shape[1], device='cuda')[None] < lengths[:, None]
            states = model.model(input_ids=ids, attention_mask=mask.long(), use_cache=False,
                                 output_hidden_states=True).hidden_states[21]
            vectors = pool(states, mask)
            vectors['last'] = states[torch.arange(len(batch)), lengths-1].float()
            for name, value in vectors.items():
                features.setdefault(name, []).append(value.cpu())
    return {k: torch.cat(v) for k, v in features.items()}


def fit(rows, features):
    if any(r['split'] not in ('train', 'practice') for r in rows):
        raise ValueError('Unexpected training split')
    values = torch.tensor([1. if r['layout'] == 'row' else -1. for r in rows])
    if (set(r['layout'] for r in rows) != {'row', 'col'} or features.ndim != 2
            or len(features) != len(rows) or not torch.isfinite(features).all()):
        raise ValueError('Invalid direction examples')
    weight, bias = pilot.heads._linear(features, values)
    return dict(weight=weight, bias=bias)


def evaluate(history, rows, old_x, x, features):
    all_rows = history + rows
    parent = pilot.train(history, old_x, [])
    base, _ = pilot.score(all_rows, torch.cat((old_x, x)), parent)
    indices = [i for i, r in enumerate(all_rows)
               if r['split'] in ('train', 'practice') and r['layout'] != 'text']
    held = [i for i, r in enumerate(all_rows) if r['split'] in ('explicit', 'natural')]
    results, params = {}, {}
    for name, vectors in features.items():
        if vectors.shape != (len(all_rows), x.shape[-1]) or not torch.isfinite(vectors).all():
            raise ValueError('Bad pooled features')
        head = fit([all_rows[i] for i in indices], vectors[indices])
        params[name] = head
        predictions = [audit.apply_direction(p, v.unsqueeze(0), head)
                       for p, v in zip(base, vectors, strict=True)]
        results[name] = dict(summary=audit.summarize(all_rows, predictions, base),
                             pairs=audit.pairs([all_rows[i] for i in held], [predictions[i] for i in held]),
                             predictions=pilot.fingerprint(predictions))
    return results, params


def run(source, folder, out, verify):
    from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha

    torch.set_num_threads(1)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected backbone')
    history, old_x = pilot.load(source)
    rows, x = capture.load(folder / 'layout.pt')
    files = [Path(m.__file__) for m in (audit, capture, pilot, pilot.heads)]
    files.extend([Path(__file__), source / 'capture.pt', folder / 'layout.pt'])
    inputs = {p.name: audit.digest(p) for p in files}
    path = out / 'features.pt'
    if not verify:
        out.mkdir(parents=True, exist_ok=False)
        torch.save(extract(history + rows), path)
    features = torch.load(path, weights_only=True, map_location='cpu')
    if set(features) != {'mean', 'weighted', 'last'}:
        raise ValueError('Missing pooling control')
    features['prompt'] = torch.cat((old_x[:, 0], x[:, 0]))
    results, params = evaluate(history, rows, old_x, x, features)
    report = dict(format='spora-ui-layout-pooling-v1', synthetic=True, base=WEIGHT_SHA,
                  inputs=inputs, features=audit.digest(path), cases=pilot.fingerprint(history + rows),
                  results=results)
    report_path = out / 'result.json'
    heads_path = out / 'heads.pt'
    if verify:
        saved = torch.load(heads_path, weights_only=True, map_location='cpu')
        if (json.loads(report_path.read_bytes()) != report or saved.keys() != params.keys()
                or any(saved[m].keys() != head.keys() or any(
                    saved[m][k].dtype != v.dtype or not torch.equal(saved[m][k], v)
                    for k, v in head.items()) for m, head in params.items())):
            raise ValueError('Pooling replay mismatch')
        print('Verified pooling replay')
    else:
        torch.save(params, heads_path)
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for name, result in results.items():
        print(name, result['pairs'], {k: v['exact'] for k, v in result['summary'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.folder, args.out, args.verify)
