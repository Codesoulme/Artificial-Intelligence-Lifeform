"""Diagnose answer generation after atomic replay; never a held-out release score."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_atomic_write as writer
from scripts import audit_spora_pointer_transfer as trial
from scripts import run_spora_revision_pairs as suite
from scripts.run_spora_revision_pairs import file_sha256, journal_path, read, save


def check(probe, evidence, events):
    if 'single' not in probe:
        return suite.evaluate_read(probe, evidence, events)
    return bool(evidence and evidence.get('kind') == 'structured_memory_answer'
                and evidence['key'] == probe['key'] and evidence['identity_text'] == probe['name']
                and evidence['relation_label'] == 'occupation' and evidence['local_version'] == 2
                and evidence['fact_text'] == probe['single'])


def evaluate(output):
    import torch

    root = output / 'read-diagnostic'
    root.mkdir(exist_ok=False)
    sources = {str(p): file_sha256(p) for p in (Path(__file__), output / 'manifest.json', output / 'isolated.pt',
                                               journal_path(output / 'isolated.pt'))}
    data = read(trial.DATA)
    chat, events, checks, regression = writer.reopen(output)
    head = trial.reader.load_pointer(chat, data)
    save(root / 'replay.json', {'checks': checks, 'regression': regression})
    print('replayed', len(checks), 'unchanged', sum(r['unchanged'] for r in regression), flush=True)
    rows, expected, groups = [], {}, {arm: {} for arm in trial.ARMS}
    torch.cuda.reset_peak_memory_stats()
    with (root / 'answers.jsonl').open('x', encoding='utf-8') as stream:
        for i, probe in enumerate(trial.matrix(data)):
            key = ('diagnostic', i)
            expected[key] = ({'entity_key': probe['key']}, probe)
            row = {'probe': probe}
            for arm in (trial.ARMS if i % 2 == 0 else trial.ARMS[::-1]):
                result = trial.generate(chat, head, probe['question'], arm)
                if 'values' in probe:
                    result.update(trial.score(probe, result['result']['answer'], data['people']))
                row[arm] = groups[arm][key] = result
            evidence = row['pointer']['evidence']
            row['correct'] = evidence == row['native']['evidence'] and check(probe, evidence, events)
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            print(i + 1, row['correct'], row['pointer'].get('ordered_once'), flush=True)
    if (any(file_sha256(Path(p)) != sha for p, sha in sources.items())
            or writer.inputs() != read(output / 'manifest.json')['inputs']):
        raise ValueError('Read inputs changed')
    summary = trial.summarize(rows, regression, data['gates'])
    sources.update({str(p): file_sha256(p) for p in (root / 'answers.jsonl', root / 'replay.json')})
    # Label the reviewer timeline only, never the model input.
    labeled = [{**e, 'fact_text': writer.PREFIX.get(e['relation'], '') + e['fact_text']} for e in events]
    pairs, mapping = suite.anonymize(expected, groups, labeled)
    suite.write_review(root / 'review', sources, pairs, mapping)
    save(root / 'result.json', {'scope': 'synthetic_diagnostic', 'summary': summary, 'sources': sources,
         'settings': trial.SETTINGS, 'memory_fraction': .95, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
         'reviewed': False, 'publishable': False, 'review_criteria': data['review'], 'gates': data['gates']})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    evaluate(parser.parse_args().output.resolve())
