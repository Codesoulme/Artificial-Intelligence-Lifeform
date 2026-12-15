"""Score the same utterance under independent catalog entries, without answer codes."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_action_outcomes as outcomes


choice = outcomes.choice
recall = choice.recall
audit = recall.audit
FRESH = (
    ('最小的打头', '最大的打头', '正的数留下，其他去掉', '负的数留下，其他去掉'),
    ('一路从小排到大', '一路从大排到小', '把零和小于零的都去掉', '把零和大于零的都去掉'),
    ('数值越小越靠前', '数值越大越靠前', '比零还大的才要', '比零还小的才要'),
    ('先显示最小值再往上排', '先显示最大值再往下排', '非正的一个也不要', '非负的一个也不要'),
)


def suffix_mask(prefix, total, width):
    if ((prefix < 1).any() or (prefix >= total).any() or (total > width).any()):
        raise ValueError('Invalid action span')
    pos = torch.arange(1, width, device=prefix.device)[None]
    return (pos >= prefix[:, None]) & (pos < total[:, None])


def collect(pairs):
    from scripts.deepseek_local_baseline import MODEL
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 8):
            batch = pairs[start:start+8]
            prefix = [tokenizer.encode(t, add_special_tokens=False) for t, _ in batch]
            target = [tokenizer.encode(q, add_special_tokens=False) for _, q in batch]
            seq = [torch.tensor(p + q) for p, q in zip(prefix, target, strict=True)]
            ids = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True).cuda()
            lengths = torch.tensor([len(s) for s in seq], device='cuda')
            offsets = torch.tensor([len(p) for p in prefix], device='cuda')
            mask = torch.arange(ids.shape[1], device='cuda')[None] < lengths[:, None]
            valid = suffix_mask(offsets, lengths, ids.shape[1])
            hidden = model.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[:, :-1][valid]).float()
            losses = torch.nn.functional.cross_entropy(logits, ids[:, 1:][valid], reduction='none')
            scores.extend([-v.double().sum().item() for v in losses.split(valid.sum(1).tolist())])
    return scores


def evaluate(items, scores):
    if scores.shape != (len(items), 4) or not torch.isfinite(scores).all() or (scores > 0).any():
        raise ValueError('Invalid action log likelihoods')
    guesses = {item: choice.LABELS[int(v.argmax())] if (v == v.max()).sum() == 1 else None
               for item, v in zip(items, scores, strict=True)}
    success = [guesses[item] == choice.LABELS[i % 4] for i, item in enumerate(items[:64])]
    groups = [dict(exact=sum(success[j:j+16]),
                   opposite=sum(success[i] and success[i+1] for i in range(j, j+16, 2)))
              for j in range(0, 64, 16)]
    pairs = recall.capture.pairs()
    actions = [[guesses[p] for p in recall.capture.split(r['question'])] for r in pairs]
    exact = {}
    for row, labels in zip(pairs, actions, strict=True):
        key = row['split']
        exact[key] = exact.get(key, 0) + (labels == row['selected'])
    return dict(groups=groups, pairs=exact, guesses=guesses)


def run(source, spoken_dir, folder, verify):
    recall.run(source, spoken_dir, folder, verify=True)
    evidence = json.loads((spoken_dir / 'feedback' / 'evidence.json').read_bytes())
    samples = recall.observations(evidence['journal'])
    active = evidence['stages']['learned']['active']
    options = choice.options(recall.memory.ActionMemory(choice.LABELS, samples, active))
    items = choice.cases() + [s for group in outcomes.EXTRA + FRESH for s in group]
    if len(set(items)) != 64 or set(items[48:]).intersection(recall.capture.phrases()):
        raise ValueError('Repeated channel case')
    items += sorted(set(recall.capture.phrases()) - set(items))
    pairs = [(f'操作：{label}\n用户的说法：', phrase) for names in options.values()
             for phrase in items for label in names]
    path = folder / 'channel.json'
    if verify:
        saved = json.loads(path.read_bytes())
        raw = saved['scores']
    else:
        if path.exists():
            raise FileExistsError(path)
        raw = collect(pairs)
    scores = torch.tensor(raw, dtype=torch.double).reshape(len(options), len(items), 4)
    results = {}
    for name, batch in zip(options, scores, strict=True):
        results[name] = evaluate(items, batch)
        print(name, results[name]['groups'], results[name]['pairs'])
    report = dict(format='spora-ui-action-channel-v1', synthetic=True, scores=raw, results=results,
                  cases=choice.pilot.fingerprint(pairs), source=audit.digest(folder / 'result.json'),
                  scripts={Path(f).name: audit.digest(Path(f)) for f in
                           (__file__, choice.__file__, outcomes.__file__)})
    if verify:
        if saved != report:
            raise ValueError('Channel replay mismatch')
    else:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'spoken_dir', 'folder'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.spoken_dir, args.folder, args.verify)
