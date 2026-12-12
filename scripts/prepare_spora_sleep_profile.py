"""Create an isolated learned profile that uses a sleep tensor candidate."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    source = args.source_profile
    output = args.output_profile
    if output.exists():
        raise FileExistsError('Preserve the previous isolated sleep profile')
    required = (
        source / 'learned-revision-state.json',
        source / 'learned-revision-provenance.pt',
        args.tensor_candidate,
    )
    if not all(path.is_file() for path in required):
        raise ValueError('Source profile or tensor candidate is incomplete')
    if args.gate is not None:
        gate = json.loads(args.gate.read_text(encoding='utf-8'))
        if not (
            isinstance(gate, dict)
            and gate.get('tensor_candidate', {}).get('gate', {}).get('passed')
        ):
            raise ValueError('Sleep tensor candidate gate did not pass')

    output.mkdir(parents=True)
    shutil.copy2(
        source / 'learned-revision-state.json',
        output / 'learned-revision-state.json',
    )
    shutil.copy2(
        source / 'learned-revision-provenance.pt',
        output / 'learned-revision-provenance.pt',
    )
    shutil.copy2(
        args.tensor_candidate,
        output / 'learned-revision-associations.pt',
    )
    source_segments = source / 'ledger-segments'
    if source_segments.is_dir():
        shutil.copytree(source_segments, output / 'ledger-segments')

    files = {
        path.relative_to(output).as_posix(): digest(path)
        for path in output.rglob('*')
        if path.is_file()
    }
    manifest = {
        'format': 'spora-sleep-profile-v1',
        'source_profile': str(source.resolve()),
        'tensor_candidate': str(args.tensor_candidate.resolve()),
        'files': files,
    }
    (output / 'sleep-profile-manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-profile', type=Path, required=True)
    parser.add_argument('--tensor-candidate', type=Path, required=True)
    parser.add_argument('--output-profile', type=Path, required=True)
    parser.add_argument(
        '--gate',
        type=Path,
        help='Optional sleep command JSON proving the tensor candidate passed',
    )
    options = parser.parse_args()
    if options.source_profile.resolve() == options.output_profile.resolve():
        parser.error('--source-profile and --output-profile must differ')
    main(options)
