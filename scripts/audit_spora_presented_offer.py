"""Compare an exact displayed offer with inferred uniqueness on real journals."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_cross_turn_lifecycle import CODEC_SEED, SLOTS, episodes, replay_episode, snapshot
from scripts.audit_spora_relation_updates import FILES, MODEL, digest, frozen_digest, store_json, torch
from scripts.audit_spora_scoped_revision import load_frozen_study
from spora.research_open_vocab_dialogue import read_tokens
from spora.research_open_vocab_history import AlignedVocabulary
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora.research_open_vocab_offers import OpenVocabularyOffers


def verify_boundary_cases(path, sample, tokenizer, organism, vocabulary, binding):
    scopes, initial, words, _ = sample
    store = JournalOpenVocabularyStore(path, organism, vocabulary, binding, CODEC_SEED).create(SLOTS)
    ids = lambda value: tokenizer.encode(value, add_special_tokens=False)
    for (name, field), value in zip(scopes, initial, strict=True):
        store.register(name, field)
        store.write(name, field, ids(value), correction=False)
    queue = OpenVocabularyOffers(store)
    rows = []

    def propose(index, values, turn):
        return queue.propose_options(*scopes[index], [ids(value) for value in values],
                                     turn=turn, valid_through=turn + 12)

    def option(handle, turn, choice=0):
        return next(item for item in queue.open_options(turn=turn)
                    if item.proposal == handle and item.option == choice)

    def confirm(label, turn, want, *, scope=None, authorized=True, refreshed=None):
        before = snapshot(store, tokenizer)
        revision = store.revision
        outcome, _ = queue.confirm_presented(turn=turn, authorized=authorized, scope=scope)
        after = snapshot(store, tokenizer)
        if outcome != want:
            raise ValueError(f'{label}: expected {want}, got {outcome}')
        if outcome != 'committed' and refreshed is None and (after != before or store.revision != revision):
            raise ValueError(f'{label}: rejected reply changed formal memory')
        if refreshed is not None and after != refreshed:
            raise ValueError(f'{label}: wrong records after journal reload')
        rows.append({'case': label, 'expected': want, 'result': outcome, 'before': before, 'after': after})
        return after

    first = propose(0, words[0][1:], 1)
    second = propose(1, words[1][1:2], 1)
    confirm('two_open_without_presentation', 2, 'unbound_presentation')
    chosen = queue.present(option(first, 2, 1), turn=2)
    confirm('same_turn_is_not_a_reply', 2, 'not_reply_turn')
    confirm('cannot_switch_scope', 3, 'wrong_presentation_scope', scope=second.scope)
    after = confirm('selected_option_with_two_open_scopes', 3, 'committed', scope=first.scope)
    if after != [words[0][2], initial[1]] or option(second, 3).tokens != tuple(ids(words[1][1])):
        raise ValueError('The displayed alternative crossed fields or discarded a different offer')
    confirm('repeated_confirmation', 3, 'unbound_presentation')
    queue.present(option(second, 3), turn=3)
    replacement = propose(1, words[1][2:], 4)
    confirm('replaced_proposal', 4, 'superseded')
    queue.present(option(replacement, 4), turn=4)
    confirm('topic_shift_or_no_authorization', 5, 'held', authorized=False)
    confirm('topic_shift_consumed_preview', 5, 'unbound_presentation')
    queue.present(option(replacement, 6), turn=6)
    confirm('intervening_turn_expired', 8, 'presentation_expired')
    queue.present(option(replacement, 8), turn=8)
    other = JournalOpenVocabularyStore(path, organism, vocabulary, binding, CODEC_SEED).reload()
    other.write(*scopes[1], ids(words[1][1]), correction=True)
    confirm('concurrent_change_in_its_record', 9, 'revision_changed', refreshed=[words[0][2], words[1][1]])

    final = propose(0, words[0][1:2], 9)
    queue.present(option(final, 9), turn=9)
    new_queue = OpenVocabularyOffers(store)
    if new_queue.confirm_presented(turn=10, authorized=True) != ('unbound_presentation', None):
        raise ValueError('A new session adopted a pending preview')
    if snapshot(store, tokenizer) != [words[0][2], words[1][1]]:
        raise ValueError('A fresh session changed memory')
    rows.append({'case': 'new_session_cannot_confirm', 'expected': 'unbound_presentation',
                 'result': 'unbound_presentation'})
    other.reload()
    other.write(*scopes[1], ids(words[1][2]), correction=True)
    confirm('unrelated_revision_does_not_block_selected_option', 10, 'committed',
            refreshed=[words[0][1], words[1][2]])
    restored = other.reload()
    history = [[key, tokenizer.decode(read_tokens(restored.state, restored.vocab, key, event),
                                      skip_special_tokens=True)]
               for event, key in enumerate(restored.state.owners)]
    expected_history = [[0, initial[0]], [1, initial[1]], [0, words[0][2]],
                        [1, words[1][1]], [1, words[1][2]], [0, words[0][1]]]
    if history != expected_history or chosen.option != 1 or restored.digests != store.digests:
        raise ValueError('Boundary-case history does not match committed changes')
    return {'rows': rows, 'history': history, 'sha256': digest(path)}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    base = (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / tag for tag in FILES))
    sources = {path: digest(path) for path in (
        *base, args.layer22 / 'comparison.json', Path(__file__),
        Path('scripts/audit_spora_cross_turn_lifecycle.py'), Path('spora/research_open_vocab_offers.py'),
        Path('spora/research_pending_offers.py'), Path('spora/research_open_vocab_journal.py'),
        args.previous / 'result.json', args.previous / 'lifecycle.pt',
    )}
    previous = json.loads((args.previous / 'result.json').read_text(encoding='utf-8'))
    pinned = {Path(p).resolve(): sha for p, sha in previous['sources'].items()}
    if previous['weights_sha256'] != sources[args.previous / 'lifecycle.pt'] or any(
        pinned.get(path.resolve()) != sources[path] for path in base
    ):
        raise ValueError('The recorded decisions belong to other model inputs')
    tokenizer, pretrained, _, runtime, identity, _ = load_frozen_study(args.checkpoint, args.layer22, sources, ())
    if identity != previous['individual_sha256']:
        raise ValueError('The recorded decisions belong to another individual')
    vocab = AlignedVocabulary(pretrained.get_output_embeddings().weight.detach().cpu(), runtime.organism.config.memory_width,
                              CODEC_SEED, tokenizer.eos_token_id)
    binding = {'identity': identity, 'recorded_policy': previous['weights_sha256']}
    cases = list(episodes('held'))
    output = {}
    with torch.inference_mode():
        for arm, values in previous['arms'].items():
            output[arm] = {}
            for need in (False, True):
                label = 'displayed_option' if need else 'unique_open_offer'
                totals = Counter()
                rows = []
                for i, (case, log) in enumerate(zip(cases, values['episodes'], strict=True)):
                    turns = log['turns']
                    if [row['text'] for row in turns] != [step.text for step in case[-1]]:
                        raise ValueError('Archived decisions do not match the held dialogue')
                    decisions = [row['decisions'] for row in turns]
                    scores, trace, journal = replay_episode(
                        case, {}, None, tokenizer, (args.output / f'{arm}-{label}-{i}.sqlite3').resolve(),
                        runtime.organism, vocab, binding, fixed_decisions=decisions, require_presentation=need
                    )
                    if not need and trace != turns:
                        raise ValueError(f'The original replay changed in {arm}, case {i}')
                    totals.update(scores)
                    rows.append({'turns': trace, 'journal': journal})
                output[arm][label] = {'summary': totals, 'episodes': rows}
                print(arm, label, dict(totals), flush=True)
        if output['oracle']['displayed_option']['summary']['current_exact'] != 56:
            raise ValueError('Given the right actions, presentation changed the expected conversation')
        boundaries = verify_boundary_cases((args.output / 'boundaries.sqlite3').resolve(), cases[0],
                                           tokenizer, runtime.organism, vocab, binding)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(p) != h for p, h in sources.items()):
        raise ValueError('A source or the original individual changed')
    store_json(args.output / 'result.json', {'replays': output, 'boundaries': boundaries,
               'sources': {str(p): h for p, h in sources.items()}, 'individual_sha256': identity,
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})
    print('boundary cases',len(boundaries['rows']),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'previous', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
