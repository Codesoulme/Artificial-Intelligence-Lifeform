"""Run bounded evidence replay and validation over the revision event ledger."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, load_full_streamed, load_integrated_runtime,
)
from spora.research_learned_revision_state import LearnedRevisionState


def main(args):
    started = perf_counter()
    args.profile.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
    )
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(
        args.checkpoint,
        base,
        MODEL,
        disposable_base=True,
    )
    learned = LearnedRevisionState.from_files(
        args.head,
        args.result,
        runtime.decoder.base,
        tokenizer,
        state_path=args.profile / 'learned-revision-state.json',
        tensor_primary=True,
    )
    plan = learned.run_sleep_replay(
        budget=args.budget,
        after_version=args.after_version,
        commit=not args.no_commit,
    )
    if args.tensor_candidate is not None:
        candidate = learned.write_sleep_tensor_candidate(
            plan,
            args.tensor_candidate,
        )
        plan['tensor_candidate'] = {
            'path': str(candidate.path),
            'sha256': candidate.sha256,
            'gate': candidate.gate,
        }
    plan['revision'] = learned.revision
    plan['seconds'] = perf_counter() - started
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    return (
        0
        if args.tensor_candidate is None
        or plan['tensor_candidate']['gate']['passed']
        else 2
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=64)
    parser.add_argument('--after-version', type=int, default=0)
    parser.add_argument('--no-commit', action='store_true')
    parser.add_argument(
        '--tensor-candidate',
        type=Path,
        help='Optional output path for a gated low-rank tensor candidate',
    )
    options = parser.parse_args()
    if not 1 <= options.budget <= 256:
        parser.error('--budget must be between 1 and 256')
    if options.after_version < 0:
        parser.error('--after-version must be nonnegative')
    raise SystemExit(main(options))
