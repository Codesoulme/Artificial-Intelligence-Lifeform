"""Verify the pinned v1 time probe without changing its original sources or scores."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_time_trace as original

audit, study = original.audit, original.study


def verify_rows(result, plans):
    names = {*study.ARMS, *(f'layer{n}_{k}' for n in study.LAYERS for k in ('key', 'control'))}
    for plan, stored, check in zip(plans, result['cases'], result['checks'], strict=True):
        _, _, _, parsed, record = plan
        if audit.canonical(record) != audit.canonical({**stored, 'rows': []}):
            raise ValueError('Changed inclusion or record')
        method = 'regenerated' if check['parallel_differences'] else 'parallel'
        if check['mismatch'] is not None or check['method'] != method:
            raise ValueError('Unresolved generation check')
        keys = [(k, b) for k in ('old', 'new') for b in (False, True)] if parsed else []
        for (key, reverse), row in zip(keys, stored['rows'], strict=True):
            order = ('old', 'new') if key == 'old' else ('new', 'old')
            if (row['key'] != key or row['reverse'] is not reverse
                    or row['positions'] != [parsed[1][k][1] for k in order]
                    or row['top_label'] not in ('correct', 'other', 'outside')):
                raise ValueError('Changed probe or intervention')
            m = row['margins']
            if set(m) != names or not m['clean'] == m['before'] == m['same']:
                raise ValueError('Missing arm or negative control mismatch')
    # JSON arrays have no tuple/list distinction. Keep numeric and boolean types exact.
    if audit.canonical(study.summarize(result['cases'])) != audit.canonical(result['summary']):
        raise ValueError('Changed summary')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('capture_sha256')
    parser.add_argument('probe_sha256')
    args = parser.parse_args()
    result = audit.pinned_json(args.root/'probe.json', args.probe_sha256)
    sources = {str(p.relative_to(ROOT)): audit.sha(p) for p in (Path(original.__file__), Path(study.__file__))}
    if (result['capture'] != args.capture_sha256 or result['sources'] != sources
            or result['synthetic'] is not True or result['publishable'] is not False):
        raise ValueError('Changed bindings')
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    verify_rows(result, original.inputs(args.root, args.capture_sha256, tok))
    print('Verified capture, reports and summary (scores not rerun):', audit.canonical(result['summary']))


if __name__ == '__main__':
    main()
