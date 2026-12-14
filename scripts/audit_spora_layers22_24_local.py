"""Read back versioned memory after reopening the alternate two-layer SPORA layout."""

import argparse
from pathlib import Path

from scripts.audit_spora_layer22_local import ROOT, compare_layout, digest, store_json


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    paths = (Path(__file__), ROOT / 'scripts/spora_version_chat.py', ROOT / 'scripts/audit_spora_layer22_local.py',
             ROOT / 'spora_version_chat.cmd', args.checkpoint,
             *(layer / name for layer in (args.layer22, args.layer24) for name in ('attention.pt', 'comparison.json')))
    sources = {str(path): digest(path) for path in paths}
    report = compare_layout(args.output / 'layers22_24',
                            ('--recurrent-layers22-24', args.checkpoint, args.layer22, args.layer24), args.composition)
    if any(digest(Path(path)) != value for path, value in sources.items()):
        raise ValueError('A verified input changed during the local replay')
    store_json(args.output / 'result.json', {'layout': [22, 24], 'replay': report, 'sources': sources})
    if (not all(row['passed'] for row in report['first'] + report['restart'])
            or not report['archive_readonly'] or report['integrity'] != 'ok' or report['records'] != 5):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'checkpoint', 'layer22', 'layer24'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--composition', type=Path, default=Path('runs/spora-typed-composition-v1'))
    main(parser.parse_args())
