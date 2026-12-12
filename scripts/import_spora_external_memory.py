"""Import a local document or web page into the untrusted memory queue."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, load_full_streamed, load_integrated_runtime,
)
from spora.research_explicit_facts import load_fact_payload_file
from spora.research_external_sources import ingest_document, ingest_web
from spora.research_learned_revision_state import LearnedRevisionState


def main(args):
    started = perf_counter()
    args.profile.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    learned = LearnedRevisionState.from_files(
        args.head,
        args.result,
        runtime.decoder.base,
        tokenizer,
        state_path=args.profile / 'learned-revision-state.json',
        tensor_primary=True,
    )
    explicit_facts = (
        load_fact_payload_file(args.facts)
        if args.facts is not None
        else None
    )
    if args.document is not None:
        ingested = ingest_document(
            learned,
            args.document,
            max_chars=args.max_chars,
            ocr=not args.no_ocr,
            explicit_facts=explicit_facts,
        )
        source = {'kind': 'document', 'path': str(args.document.resolve())}
    else:
        ingested = ingest_web(
            learned,
            args.url,
            max_chars=args.max_chars,
            rendered=args.rendered,
            browser=args.browser,
            explicit_facts=explicit_facts,
        )
        source = {'kind': 'web', 'url': args.url}
    summary = {
        'source': source,
        'chunks': len(ingested),
        'characters': sum(len(chunk.text) for chunk in ingested),
        'spans': sum(chunk.span_count for chunk in ingested),
        'facts': ingested.facts,
        'ledger_event_count': learned.state.ledger_event_count,
        'ledger_segment_count': len(learned.state.ledger_segments),
        'ledger_head_hash': learned.state.ledger_head_hash,
        'pending': len(learned.state.pending),
        'revision': learned.revision,
        'seconds': perf_counter() - started,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--document', type=Path)
    source.add_argument('--url')
    parser.add_argument(
        '--facts',
        type=Path,
        help='Optional explicit spora-explicit-facts-v1 JSON metadata file',
    )
    parser.add_argument('--max-chars', type=int, default=384)
    parser.add_argument('--no-ocr', action='store_true',
                        help='Disable OCR fallback for scanned PDF pages')
    parser.add_argument('--rendered', action='store_true',
                        help='Use a local headless browser instead of raw HTTP')
    parser.add_argument('--browser', type=Path,
                        help='Optional Edge, Chrome, or Chromium executable')
    options = parser.parse_args()
    if options.url is not None and not re.match(r'^https?://', options.url):
        parser.error('--url must use http or https')
    if (options.rendered or options.browser) and options.url is None:
        parser.error('--rendered and --browser require --url')
    if not 64 <= options.max_chars <= 2048:
        parser.error('--max-chars must be between 64 and 2048')
    main(options)
