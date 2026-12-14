"""Gold-span event pairing on train_base only. Run as a module from the repo root.

The output directory must be new and under runs. This is not an end-to-end extractor.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True

import torch

from scripts.spora_version_chat import FrozenTurnFeatures, base, local_model
from scripts.audit_spora_oracle_candidate_baselines import baseline as published_baseline
from scripts.train_spora_event_set import ROOT, SOURCE, collect, digest
from scripts.train_spora_trigger_roles import check_offsets
from spora.research_oracle_event_pairing import PairingHead, baseline, enumerate_events, fit, metrics, predict


def text_hash(text):
    return sha256(text.encode('utf-8')).hexdigest()


def main(args):
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists():
        raise ValueError('Output must be a new directory inside runs')
    # Reserve the directory before doing expensive work; never reuse partial results.
    output.mkdir(parents=True, exist_ok=False)
    weights = sorted(Path(base.MODEL).glob('*.safetensors'))
    if not weights:
        raise ValueError('Base model weights missing')
    model_metadata = [Path(base.MODEL) / name for name in
                      ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                       'special_tokens_map.json', 'model.safetensors.index.json')
                      if (Path(base.MODEL) / name).is_file()]
    paths = [SOURCE, Path(__file__), ROOT / 'spora/research_oracle_event_pairing.py',
             ROOT / 'spora/research_event_set.py', ROOT / 'scripts/train_spora_event_set.py',
             ROOT / 'scripts/train_spora_trigger_roles.py', ROOT / 'scripts/spora_version_chat.py',
             ROOT / 'scripts/audit_spora_dialogue_working_state.py', args.checkpoint,
             ROOT / 'reports/spora-event-pair-ambiguity-audit-20261127.md',
             ROOT / 'reports/spora-event-candidate-pairing-research-20261127.md',
             ROOT / 'reports/spora-oracle-candidate-baselines-20261127.md',
             ROOT / 'scripts/audit_spora_oracle_candidate_baselines.py',
             *(layer / name for layer in args.layers for name in ('attention.pt', 'comparison.json')),
             *weights, *model_metadata]
    provenance = {str(path.resolve()): digest(path) for path in paths}
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    groups, exclusions, source_counts = collect(args.max_chars, args.max_events)
    by_text = defaultdict(list)
    for group in groups:
        by_text[group['text']].append(group)
    # Split by exact source text before selection or vocabulary construction.
    train_pool = [t for t in by_text if int(text_hash(t)[:8], 16) % 5 != 0]
    dev_pool = [t for t in by_text if int(text_hash(t)[:8], 16) % 5 == 0]
    train_texts = train_pool[:args.train_texts] if args.train_texts else train_pool
    if args.dev_multi:
        multi_pool = [t for t in dev_pool if any(len(g['events']) > 1 for g in by_text[t])]
        if args.dev_hard:
            # Diagnostic selection uses development annotations; this is not final evaluation.
            multi_pool = [t for t in multi_pool if any(
                len(g['events']) > 1 and
                Counter(g['events']) != Counter(published_baseline(
                    sorted({a for event in g['events'] for a in event}), 'cartesian'))
                for g in by_text[t])]
        if len(multi_pool) < args.dev_multi:
            raise ValueError('Insufficient development texts with multiple events')
        dev_texts = multi_pool[:args.dev_multi]
        dev_texts += [t for t in dev_pool if t not in dev_texts][:args.dev_texts - len(dev_texts)]
    else:
        dev_texts = dev_pool[:args.dev_texts] if args.dev_texts else dev_pool
    if (args.train_texts and len(train_texts) != args.train_texts or
            args.dev_texts and len(dev_texts) != args.dev_texts):
        raise ValueError('Insufficient distinct eligible texts for requested selection')
    selected = {'train': [g for t in train_texts for g in by_text[t]],
                'development': [g for t in dev_texts for g in by_text[t]]}
    for partition in selected:
        for g in selected[partition]:
            candidates, enumeration = enumerate_events(g['events'], args.max_candidates)
            g['enumeration'] = enumeration
            g['candidates'] = candidates
            if candidates is None:
                exclusions.append(g['info'] | {'partition': partition, 'reasons': [enumeration['reason']],
                                                'enumeration': enumeration})
    train = [g for g in selected['train'] if g['candidates'] is not None]
    roles = {role: i for i, role in enumerate(sorted({a[0] for g in train for e in g['events'] for a in e}))}
    types = {kind: i for i, kind in enumerate(sorted({g['type'] for g in train}))}
    if not train or not roles or not types:
        raise ValueError('No representable training groups')
    dev = []
    for g in selected['development']:
        if g['candidates'] is None:
            continue
        reasons = []
        if g['type'] not in types:
            reasons.append('unseen_type')
        if any(a[0] not in roles for a in g['enumeration']['nodes']):
            reasons.append('unseen_role')
        if reasons:
            exclusions.append(g['info'] | {'partition': 'development', 'reasons': reasons,
                                            'enumeration': g['enumeration']})
        else:
            dev.append(g)
    if not dev:
        raise ValueError('No representable development groups')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    texts = list(dict.fromkeys(g['text'] for g in train + dev))
    for text in texts:
        check_offsets(tokenizer, text)
    features = {}
    with local_model([args.checkpoint, *args.layers]) as model:
        model.eval().requires_grad_(False)
        extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=23, single_sequence=True)
        for text in texts:
            with torch.inference_mode():
                value = extract([text])[0].detach().cpu().float().clone()
            if value.ndim != 2 or len(value) != len(text):
                raise ValueError('Character feature alignment failed')
            features[text] = value.clone()
    del model, extract
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def example(g):
        return {'features': features[g['text']], 'trigger': g['trigger'], 'nodes': g['enumeration']['nodes'],
                'candidates': g['candidates'], 'gold': set(g['events']), 'roles': roles,
                'type_index': types[g['type']]}

    examples = {'train': [example(g) for g in train], 'development': [example(g) for g in dev]}
    head = PairingHead(next(iter(features.values())).shape[-1], len(roles), len(types))
    losses = fit(head, examples['train'], args.steps, args.batch_size, args.seed, args.learning_rate)
    summary, details = {}, {}
    for partition, data in [('train', train), ('development', dev)]:
        predictions = {key: [] for key in ('model_unknown', 'model_gold_count',
                                             'baseline_unknown', 'baseline_gold_count',
                                             'published_singletons', 'published_one_if_unique',
                                             'published_cartesian')}
        entries = []
        for g, e in zip(data, examples[partition], strict=True):
            with torch.inference_mode():
                scores = head(e['features'], e['trigger'], e['nodes'], e['candidates'], roles,
                              e['type_index']).sigmoid().tolist()
            # The unknown-count model is capped, with its threshold applied before the cap.
            ranked = predict(scores, e['candidates'], args.threshold)
            ranked.sort(key=lambda c: (-scores[e['candidates'].index(c)], c))
            values = {'model_unknown': ranked[:args.max_events],
                      'model_gold_count': predict(scores, e['candidates'], args.threshold, len(g['events'])),
                      'baseline_unknown': baseline(e['candidates'])[:args.max_events],
                      'baseline_gold_count': baseline(e['candidates'], len(g['events'])),
                      **{'published_' + mode: published_baseline(e['nodes'], mode)
                         for mode in ('singletons', 'one_if_unique', 'cartesian')}}
            for key, value in values.items():
                predictions[key].append(value)
            entries.append(g['info'] | {'enumeration': g['enumeration'],
                           'candidates': [{'arguments': c, 'model_score': s} for c, s in zip(e['candidates'], scores)],
                           'threshold_passed_before_cap': len(ranked), 'predictions': values})
        summary[partition] = {}
        for name, pred in predictions.items():
            shared = [i for i, g in enumerate(data) if len({a for e in g['events'] for a in e}) < sum(map(len, g['events']))]
            multi = [i for i, g in enumerate(data) if len(g['events']) > 1]
            summary[partition][name] = {'all': metrics(data, pred),
                                        'multiple_events': metrics([data[i] for i in multi], [pred[i] for i in multi]),
                                        'shared_arguments': metrics([data[i] for i in shared], [pred[i] for i in shared])}
        details[partition] = entries
    if any(digest(Path(path)) != value for path, value in provenance.items()):
        raise RuntimeError('An input changed during the experiment')
    artifact = output / 'pairing_head.pt'
    torch.save(head.state_dict(), artifact)
    report = {'source_sha256': provenance, 'head_sha256': digest(artifact),
              'settings': vars(args) | {'output': str(output), 'checkpoint': str(args.checkpoint),
                                         'layers': [str(p) for p in args.layers]},
              'source_counts': dict(source_counts), 'excluded': exclusions,
              'selection': {'rule': 'sha256 exact text modulo 5; development prioritization per dev_multi and dev_hard, then source order',
                            'train_pool_texts': len(train_pool), 'development_pool_texts': len(dev_pool),
                            'train_unselected_texts': len(train_pool) - len(train_texts),
                            'development_unselected_texts': len(dev_pool) - len(dev_texts),
                            'train_text_sha256': list(map(text_hash, train_texts)),
                            'development_text_sha256': list(map(text_hash, dev_texts)),
                            'selected_groups': {k: len(v) for k, v in selected.items()},
                            'scored_groups': {'train': len(train), 'development': len(dev)}},
              'roles': roles, 'event_types': types, 'loss_first': losses[0], 'loss_last': losses[-1],
              'metrics': summary, 'groups': details,
              'conditions': ['Gold event type, trigger and union of annotated role spans supplied; no gold pair edges supplied.',
                             'All scored gold events are representable in the enumerated space; candidate recall here is conditional and tautological.',
                             'Gold-count condition also supplies the number of distinct annotated events.',
                             'Unknown-count predictions use a fixed, uncalibrated threshold and output cap.',
                             'Candidates are nonempty role-unique combinations; nodes may be shared across predicted events.',
                             'Unannotated candidates are contrastive training targets, not verified false facts; metrics compare to observed annotations only.'],
              'limitations': ['Data are financial training-source texts; no independent test or automatic candidate evaluation.',
                              'Collection excludes duplicate annotation disagreement, overlength, invalid triggers, too many events and repeated roles.',
                              'Identical annotated events are merged; empty events or enumeration overflow are indeterminate and excluded.',
                              'The full-subset candidate cap and training vocabulary can exclude groups from the published baseline population; compare the baselines recomputed on scored groups.',
                              'Annotation incompleteness, missing context and multiple plausible groupings can make measured precision misleading.',
                              'No semantic validity constraints, factuality, coreference or personal memory integration.']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'metrics': summary}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    parser.add_argument('--train-texts', type=int, default=0, help='0 selects all training texts')
    parser.add_argument('--dev-texts', type=int, default=0, help='0 selects all development texts')
    parser.add_argument('--dev-multi', type=int, default=0, help='Select this many development texts containing a multi-event group')
    parser.add_argument('--dev-hard', action='store_true', help='For dev-multi select texts where the gold-candidate Cartesian baseline is not exact; diagnostic only')
    parser.add_argument('--max-chars', type=int, default=160)
    parser.add_argument('--max-events', type=int, default=4)
    parser.add_argument('--max-candidates', type=int, default=256)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=17461)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    if min(args.train_texts, args.dev_texts) < 0 or min(args.max_chars, args.max_events, args.max_candidates,
           args.steps, args.batch_size) < 1 or args.max_events > 8:
        parser.error('Counts must be positive and max-events at most eight')
    if args.learning_rate <= 0 or not 0 < args.threshold < 1:
        parser.error('Learning rate must be positive and threshold between zero and one')
    if args.dev_multi < 0 or (args.dev_multi and (not args.dev_texts or args.dev_multi > args.dev_texts)):
        parser.error('dev-multi requires a positive dev-texts at least as large')
    if args.dev_hard and not args.dev_multi:
        parser.error('dev-hard requires dev-multi')
    main(args)
