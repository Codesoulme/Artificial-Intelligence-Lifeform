"""Audit provenance-gated untrusted memory writes and restart confirmation."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_state import RevisionState
from spora.research_source_receipt import (
    create_ed25519_receipt, create_receipt, load_or_create_ed25519_keypair,
)


ROLE_SPANS = (
    RevisionSpan('person', 0, 2),
    RevisionSpan('trigger', 2, 4),
    RevisionSpan('task', 4, 6),
)


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    state_path = args.output / 'state.json'
    learned = LearnedRevisionState(
        RevisionState(), None, None, None,
        state_path=state_path, head_sha256='a' * 64,
        session_id='source-session',
    )
    learned._apply_spans('赵晴负责签到。', ROLE_SPANS)
    learned.answer('占位')
    learned.observe_source('苏瑶负责签到。', ROLE_SPANS, source_kind='web')
    learned.answer('占位')
    before = learned.answer('赵晴现在负责什么？')
    pending_before = learned.answer('有哪些待确认记忆？')

    restored = LearnedRevisionState(
        RevisionState(), None, None, None,
        state_path=state_path, head_sha256='a' * 64,
        session_id='confirmation-session',
    )
    pending_after = restored.answer('有哪些待确认记忆？')
    restored.observe('确认第1条候选记忆')
    restored.answer('占位')
    confirmed = restored.answer('苏瑶现在负责什么？')
    restored.observe_source('顾安负责签到。', ROLE_SPANS, source_kind='document')
    restored.answer('占位')
    restored.observe('拒绝第2条候选记忆')
    restored.answer('占位')
    rejected = restored.answer('苏瑶现在负责什么？')
    event = restored.state.events[-1]
    key = b'k' * 32
    tool_text = '顾安负责核对。'
    receipt = create_receipt(tool_text, source_kind='tool_receipt', key=key)
    pending_count = len(restored.state.pending)
    tampered_rejected = False
    try:
        restored.observe_source(
            tool_text, ROLE_SPANS, source_kind='tool_receipt',
            receipt=receipt, receipt_key=b'x' * 32,
        )
    except ValueError:
        tampered_rejected = len(restored.state.pending) == pending_count
    restored.observe_source(
        tool_text, ROLE_SPANS, source_kind='tool_receipt',
        receipt=receipt, receipt_key=key,
    )
    receipt_candidate = restored.state.pending[-1]
    private_key, public_key = load_or_create_ed25519_keypair(
        args.output / 'receipt-private.pem', args.output / 'receipt-public.pem',
    )
    signed_text = '沈安负责清点。'
    signed_receipt = create_ed25519_receipt(
        signed_text, source_kind='tool_receipt',
        private_key=private_key, signer_id='tool-a',
    )
    pending_count = len(restored.state.pending)
    wrong_signer_rejected = False
    try:
        restored.observe_source(
            signed_text, ROLE_SPANS, source_kind='tool_receipt',
            receipt=signed_receipt, receipt_public_key=public_key,
            expected_signer_id='tool-b',
        )
    except ValueError:
        wrong_signer_rejected = len(restored.state.pending) == pending_count
    restored.observe_source(
        signed_text, ROLE_SPANS, source_kind='tool_receipt',
        receipt=signed_receipt, receipt_public_key=public_key,
        expected_signer_id='tool-a',
    )
    signed_candidate = restored.state.pending[-1]
    checks = {
        'untrusted_did_not_overwrite': before == '赵晴签到。',
        'pending_before_restart': '第1条' in pending_before,
        'pending_after_restart': '第1条' in pending_after,
        'confirmed_after_restart': confirmed == '苏瑶签到。',
        'rejected_preserved_state': rejected == '苏瑶签到。',
        'confirmation_event_source': event['source_kind'] == 'user_confirmation',
        'confirmation_session': event['session_id'] == 'confirmation-session',
        'process_id_recorded': event['process_id'] > 0,
        'utc_time_recorded': datetime.fromisoformat(event['recorded_at_utc']).utcoffset().total_seconds() == 0,
        'decision_recorded': restored.state.decisions[-1]['status'] == 'rejected',
        'tampered_receipt_rejected': tampered_rejected,
        'tool_receipt_queued': receipt_candidate['source_receipt']['receipt_id'] == receipt['receipt_id'],
        'wrong_signer_rejected': wrong_signer_rejected,
        'ed25519_receipt_queued': signed_candidate['source_receipt']['format'] == 'spora-source-receipt-v2',
    }
    report = {
        'checks': checks,
        'revision': restored.revision,
        'events': restored.state.events,
        'pending': restored.state.pending,
        'decisions': restored.state.decisions,
        'seconds': perf_counter() - started,
    }
    (args.output / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(checks, flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
