"""Replay local generation receipts without loading model weights or exposing text."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'runs/open-base-deps'))

from spora.event_ledger import EventLedger, canonical, digest
from spora.generation_trace import marker, split_output, value_witness
from spora.research_source_receipt import create_ed25519_receipt, public_key_fingerprint, verify_receipt
from spora.runtime_binding import load_binding, verify_binding
from spora.trace_anchor import load_anchor, load_public_key, make_payload, verify_anchor
from spora.trace_witness import verify_chain
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


def seal_snapshot(snapshot):
    # One-use witness. Only the fingerprint conveyed separately is a trust anchor.
    key = Ed25519PrivateKey.generate()
    public = key.public_key()
    receipt = create_ed25519_receipt(canonical(snapshot), source_kind='model_inference',
                                     private_key=key, signer_id='spora-trace-snapshot-v1')
    return dict(receipt=receipt, public=public.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()), public_key_fingerprint(public)


def check_seal(snapshot, seal, trusted_fingerprint):
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(seal['public']))
    if public_key_fingerprint(public) != trusted_fingerprint or not verify_receipt(
            seal['receipt'], canonical(snapshot), public_key=public,
            expected_source_kind='model_inference', expected_signer_id='spora-trace-snapshot-v1'):
        raise ValueError('Untrusted or altered trace snapshot')


def check_display(result, finishes):
    receipt = result['generation_trace']
    turn, start, finish = finishes[receipt['event_hash']]
    selected = finish['selected']
    expected = dict(turn=turn, event_hash=receipt['event_hash'], native=start['native'],
                    capture='stream' if start['streamed'] else 'returned_sequences',
                    candidates=finish['outputs'], selected=selected, faithfulness='untested')
    if finish.get('witness') is not None:
        expected['witness'] = finish['witness']
    if (canonical(receipt) != canonical(expected) or result['answer'] != finish['outputs'][selected]['answer']
            or result['candidate_index'] != selected or result['provenance_route'] != start['context']['route']
            or result['think_mode'] != ('raw' if start['native'] else 'closed')):
        raise ValueError('Displayed trace or answer differs from the ledger')


def check_journal(data, finishes, witnesses):
    if data and not data.endswith(b'\n'):
        raise ValueError('Incomplete journal line')
    lines = data.splitlines(keepends=True)
    events = [json.loads(line) for line in lines]
    first = len(events) - len(witnesses)
    expected = [value_witness(e) for e in events[first:]]
    if expected:
        prior = b''.join(lines[:first])
        expected[0]['prior'] = dict(bytes=len(prior), sha256=digest(prior))
    if first < 0 or expected != [w for _, w in witnesses]:
        raise ValueError('Journal differs from value witnesses')
    generation_order = {ref: i for i, ref in enumerate(finishes)}
    linked, experiences = set(), {}
    legacy = 0
    required = {ref for ref, (_, start, finish) in finishes.items()
                if start['context'].get('record_experience') is True
                and finish['outputs'][finish['selected']]['ended']
                and finish['outputs'][finish['selected']]['answer']}
    for index, event in enumerate(events):
        witnessed = index >= first
        if event['kind'] == 'value_experience':
            key = event['id']
            if not isinstance(key, str) or not key or key in experiences:
                raise ValueError('Invalid or repeated experience')
            ref = event.get('generation_event_hash')
            experiences[key] = ref
            if ref is None and not witnessed:
                legacy += 1
                continue
            if ref not in finishes or ref in linked:
                raise ValueError('Unknown or duplicate generation reference')
            _, start, finish = finishes[ref]
            ctx = start['context']
            item = finish['outputs'][finish['selected']]
            if (not item['ended'] or not item['answer'] or event['answer'] != item['answer']
                    or event['provenance_route'] != ctx['route']):
                raise ValueError('Experience does not match the generation')
            if witnessed or 'question_sha256' in ctx:
                if (not witnessed or ref not in required or generation_order[ref] >= witnesses[index-first][0]
                        or ctx['question_sha256'] != digest(event['user_input'].encode('utf-8'))
                        or event.get('provenance_facts') != ctx['facts']):
                    raise ValueError('Experience input, facts or witness order mismatch')
            linked.add(ref)
            continue
        if event['kind'] not in {'value_feedback', 'value_outcome', 'candidate_choice'}:
            raise ValueError('Unexpected value event')
        if event.get('experience_id') not in experiences:
            raise ValueError('Feedback must follow the referenced experience')
        ref = experiences[event['experience_id']]
        if witnessed and ref is None:
            raise ValueError('Feedback refers to an unlinked experience')
        if event['kind'] == 'candidate_choice' and ref is not None:
            outputs = finishes[ref][2]['outputs']
            answers = [item['answer'] for item in outputs]
            selected = event['selected_index']
            if (type(selected) is not int or not 0 <= selected < len(answers) or len(answers) < 2
                    or not all(item['ended'] and item['answer'] for item in outputs)
                    or answers != event['candidates'] or answers[selected] != event['selected_text']):
                raise ValueError('Candidate feedback is inconsistent with generation')
    if required - linked:
        raise ValueError('Missing expected experience')
    summary = dict(journal_sha256=digest(data), linked=len(linked), unlinked=legacy)
    if witnesses:
        summary.update(witnessed_events=len(witnesses), unwitnessed_prefix=first)
    return summary


def verified_snapshot(path, tokenizer, *, expected_head=None, journal=None, display=None,
                     witness_public_key=None, runtime_binding=None, runtime_root=ROOT,
                     trace_anchor=None, anchor_public_key=None):
    """Return the exact validated rows for independent replay, never a second database read."""
    if (trace_anchor is None) != (anchor_public_key is None):
        raise ValueError('Trace anchor and anchor public key must be supplied together')
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    expected_runtime_binding = None
    if runtime_binding is not None:
        binding, expected_runtime_binding = load_binding(runtime_binding)
        verify_binding(binding, runtime_root)
    with EventLedger.open(path) as ledger:
        ledger.connection.execute('BEGIN')
        chain = ledger.verify()
        events = ledger.events()
    if not events or (expected_head is not None and chain['head_hash'] != expected_head):
        raise ValueError('Missing events or changed ledger head')
    close = marker(tokenizer, '</think>')
    pending = {}
    finishes = {}
    witnesses = []
    trace_witnesses = []
    generation_witnesses = []
    witness_snapshot = None
    turns = []
    for event in events:
        body, kind = event['payload'], event['kind']
        if event['source'] != 'runtime':
            raise ValueError('Unrecognized trace source')
        if kind == 'value.witness':
            witnesses.append((len(finishes), body))
            continue
        if kind == 'generation.start':
            text = tokenizer.decode(body['prompt'], skip_special_tokens=False).rstrip()
            if not text.endswith('<think>' if body['native'] else '</think>'):
                raise ValueError('Prompt boundary mismatch')
            if body['native'] and body['context'].get('forced_prefix'):
                raise ValueError('Forced tokens mislabeled as reasoning')
            if expected_runtime_binding is not None and body['context'].get('runtime_binding_sha256') != expected_runtime_binding:
                raise ValueError('Generation runtime binding mismatch')
            pending[event['event_id']] = (body, [[] for _ in range(body['count'])])
            generation_witnesses.append(body.get('witness') is not None)
            if body.get('witness') is not None:
                if any(body['witness'].get(k) != v for k, v in dict(
                        phase='start', input_sha256=digest(canonical(body['prompt']).encode('utf-8')),
                        model_sha256=body['context'].get('base_sha256', ''),
                        configuration_sha256=digest(canonical(body['context'].get('options', {})).encode('utf-8')),
                        context_sha256=digest(canonical(body['context']).encode('utf-8')),
                        candidate_count=body['count'], native=body['native'], streamed=body['streamed']).items()):
                    raise ValueError('Witness start does not bind the ledger generation')
                trace_witnesses.append(body['witness'])
            continue
        turn = body['turn']
        if turn not in pending:
            raise ValueError('Unexpected event order')
        start, boundaries = pending[turn]
        if kind in {'generation.finish', 'generation.abandon'} and (
                (body.get('witness') is None) != (start.get('witness') is None)):
            raise ValueError('Witness missing from one generation boundary')
        if kind == 'generation.boundary':
            boundaries[body['candidate']].append(body['prefix'])
            continue
        if kind == 'generation.abandon':
            reason = body.get('reason')
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('Invalid abandonment reason')
            if body.get('reason_sha256') != digest(reason.encode('utf-8')):
                raise ValueError('Abandonment reason digest mismatch')
            if body.get('witness') is not None:
                if (body['witness'].get('phase') != 'abandon'
                        or body['witness'].get('reason_sha256') != body['reason_sha256']
                        or body['witness'].get('turn') != start['witness'].get('turn')):
                    raise ValueError('Witness abandonment does not bind the ledger generation')
                trace_witnesses.append(body['witness'])
            turns.append(dict(turn=turn, status='abandoned', ended=False,
                              pre_answer_boundary=bool(boundaries[0]), answer_present=False))
            del pending[turn]
            continue
        if kind != 'generation.finish' or len(body['tokens']) != start['count']:
            raise ValueError('Unexpected generation result')
        if body.get('witness') is not None:
            payload = {k: body[k] for k in ('tokens', 'outputs', 'selected')}
            if any(body['witness'].get(k) != v for k, v in dict(
                    phase='finish', output_sha256=digest(canonical(payload).encode('utf-8')),
                    selected=body['selected'], candidate_count=start['count'],
                    turn=start['witness'].get('turn')).items()):
                raise ValueError('Witness finish does not bind the ledger generation')
            trace_witnesses.append(body['witness'])
        decoded = []
        for tokens, seen in zip(body['tokens'], boundaries, strict=True):
            expected = []
            if start['native'] and start['streamed']:
                expected = [tokens[:i+1] for i, t in enumerate(tokens) if t == close]
            if expected != seen:
                raise ValueError('Missing or inconsistent prior boundary')
            decoded.append(split_output(tokenizer, tokens, start['native']))
        if decoded != body['outputs'] or not 0 <= body['selected'] < len(decoded):
            raise ValueError('Transcript mismatch')
        item = decoded[body['selected']]
        finishes[event['event_hash']] = (turn, start, body)
        turns.append(dict(turn=turn, status=item['status'], ended=item['ended'],
                          pre_answer_boundary=bool(boundaries[body['selected']]),
                          answer_present=bool(item['answer'])))
        del pending[turn]
    if pending:
        raise ValueError('Unfinished generation in ledger')
    if trace_witnesses:
        if not all(generation_witnesses):
            raise ValueError('Unwitnessed generation segment cannot join a witnessed ledger')
        if witness_public_key is None:
            raise ValueError('Witness public key is required')
        public = json.loads(Path(witness_public_key).read_text(encoding='utf-8'))
        try:
            key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public['public_key']))
        except (KeyError, ValueError):
            raise ValueError('Invalid witness public key') from None
        if public_key_fingerprint(key) != public.get('fingerprint'):
            raise ValueError('Witness public key fingerprint mismatch')
        witness_snapshot = verify_chain(trace_witnesses, key)
    elif witness_public_key is not None:
        raise ValueError('Witness public key has no witness chain')
    if trace_anchor is not None:
        if witness_snapshot is None or anchor_public_key is None:
            raise ValueError('Trace anchor requires both witness and anchor public keys')
        verify_anchor(
            load_anchor(trace_anchor),
            ledger_snapshot=chain,
            witness_snapshot=witness_snapshot,
            witness_public_key=key,
            anchor_public_key=load_public_key(anchor_public_key),
        )
    snapshot = dict(format='spora-trace-snapshot-v1', **chain)
    if journal is not None:
        snapshot.update(check_journal(Path(journal).read_bytes(), finishes, witnesses))
    elif witnesses or any(s['context'].get('record_experience') and f['outputs'][f['selected']]['ended']
                          and f['outputs'][f['selected']]['answer'] for _, s, f in finishes.values()):
        raise ValueError('Witnessed runtime requires the matching journal')
    if display is not None:
        check_display(json.loads(Path(display).read_text(encoding='utf-8-sig')), finishes)
    report = dict(**chain, turns=turns, snapshot=snapshot, faithfulness='untested')
    if witness_snapshot is not None:
        report['anchor_payload'] = make_payload(chain, witness_snapshot, key)
    return report, finishes


def verify(path, tokenizer, **kwargs):
    report, _ = verified_snapshot(path, tokenizer, **kwargs)
    return report


if __name__ == '__main__':
    from transformers import AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--expected-head')
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--display', type=Path, help='Single JSON response from the free CLI')
    parser.add_argument('--witness-public-key', type=Path)
    parser.add_argument('--runtime-binding', type=Path)
    parser.add_argument('--runtime-root', type=Path, default=ROOT)
    parser.add_argument('--trace-anchor', type=Path)
    parser.add_argument('--anchor-public-key', type=Path)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--seal', type=Path)
    operation.add_argument('--check-seal', type=Path)
    parser.add_argument('--trusted-fingerprint')
    args = parser.parse_args()
    if bool(args.check_seal) != bool(args.trusted_fingerprint):
        parser.error('Use --check-seal and --trusted-fingerprint together')
    if bool(args.trace_anchor) != bool(args.anchor_public_key):
        parser.error('--trace-anchor and --anchor-public-key must be supplied together')
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    report = verify(args.path, tok, expected_head=args.expected_head, journal=args.journal, display=args.display,
                    witness_public_key=args.witness_public_key, runtime_binding=args.runtime_binding,
                    runtime_root=args.runtime_root, trace_anchor=args.trace_anchor,
                    anchor_public_key=args.anchor_public_key)
    if args.seal:
        seal, fingerprint = seal_snapshot(report['snapshot'])
        with args.seal.open('x', encoding='utf-8') as stream:
            json.dump(seal, stream, indent=2)
        report['pin_separately'] = fingerprint
    if args.check_seal:
        check_seal(report['snapshot'], json.loads(args.check_seal.read_text(encoding='utf-8')),
                   args.trusted_fingerprint)
        report['pinned_snapshot_verified'] = True
    print(json.dumps(report, indent=2))
