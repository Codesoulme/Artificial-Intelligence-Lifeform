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
        if args.compare_current_tensor is not None:
            language_gate = (
                json.loads(args.language_gate.read_text(encoding='utf-8'))
                if args.language_gate is not None
                else None
            )
            comparison = learned.compare_sleep_tensor_candidate(
                plan,
                args.compare_current_tensor,
                args.tensor_candidate,
                language_gate=language_gate,
                repeats=args.compare_repeats,
            )
            plan['tensor_comparison'] = {
                'current': comparison.current,
                'candidate': comparison.candidate,
                'structural_gate': comparison.structural_gate,
                'language_gate': comparison.language_gate,
                'publish_ready': comparison.publish_ready,
            }
    plan['revision'] = learned.revision
    plan['seconds'] = perf_counter() - started
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.tensor_candidate is None:
        return 0
    if not plan['tensor_candidate']['gate']['passed']:
        return 2
    if (
        args.compare_current_tensor is not None
        and not plan['tensor_comparison']['publish_ready']
    ):
        return 3
    return 0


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
    parser.add_argument(
        '--compare-current-tensor',
        type=Path,
        help='Compare the candidate with this current association tensor',
    )
    parser.add_argument(
        '--language-gate',
        type=Path,
        help='Optional JSON report proving at least 60 cases and 300 turns passed',
    )
    parser.add_argument('--compare-repeats', type=int, default=32)
    options = parser.parse_args()
    if not 1 <= options.budget <= 256:
        parser.error('--budget must be between 1 and 256')
    if options.after_version < 0:
        parser.error('--after-version must be nonnegative')
    if options.compare_current_tensor is not None and options.tensor_candidate is None:
        parser.error('--compare-current-tensor requires --tensor-candidate')
    if options.language_gate is not None and options.compare_current_tensor is None:
        parser.error('--language-gate requires --compare-current-tensor')
    if not 4 <= options.compare_repeats <= 512:
        parser.error('--compare-repeats must be between 4 and 512')
    raise SystemExit(main(options))
