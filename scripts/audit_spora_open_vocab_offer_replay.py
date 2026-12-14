"""Replay prepared proposals using the real DeepSeek-backed open-vocabulary journal."""

import argparse
from pathlib import Path
import time

from audit_awake_open_vocab_history import token_ids
from deepseek_output_aligned_memory import sha, write
from spora.research_open_vocab_dialogue import read_tokens
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora_open_vocab_live import open_live


def main(output):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    database = output / 'individual.sqlite3'
    live = open_live(database, init=True, journal=True)
    name = '卓听兰'
    first_drink, final_drink = '山杏冰茶300', '薄荷红茶302'
    first_work, final_work = '水文标尺员301', '河湾测绘员303'
    for command in (f'/登记 {name} 饮品', f'/登记 {name} 岗位', f'/记住 {name}的饮品是{first_drink}',
                    f'/记住 {name}的岗位是{first_work}'):
        if live.turn(command)['action'] == 'rejected':
            raise ValueError('Could not initialize the isolated journal')
    original = live.store.revision
    stale = live.propose_offer(name, 'drink', '松露麦饮299', turn=1, valid_through=8)
    current = live.propose_offer(name, 'drink', final_drink, turn=2, valid_through=8)
    work = live.propose_offer(name, 'work', '观测员297', turn=2, valid_through=8)

    def check(label, handle, status, *, scope=None, turn, authorized):
        result, transaction = live.confirm_offer(handle, scope=handle.scope if scope is None else scope,
                                                 turn=turn, authorized=authorized)
        if result != status:
            raise ValueError(f'{label}: expected {status}, got {result}')
        return dict(operation=label, outcome=result, transaction=transaction, revision=live.store.revision)

    transitions = [check('replaced', stale, 'superseded', turn=3, authorized=True),
                   check('other_address', current, 'wrong_scope', scope=work.scope, turn=3, authorized=True),
                   check('not_confirmed', current, 'held', turn=3, authorized=False)]
    lookup = live.turn(f'{name}的饮品目前记录的是什么？')
    if live.store.revision != original or lookup['action'] != 'read' or first_drink not in lookup['answer']:
        raise ValueError('An uncommitted proposal changed durable recall')
    writer = JournalOpenVocabularyStore(database, live.store.organism, live.store.vocab,
                                        live.store.sources, live.store.codec_seed).reload()
    writer.write(name, 'work', token_ids(live.dialogue.tokenizer, final_work), correction=True)
    transitions.extend([check('stale_current_record', work, 'revision_changed', turn=4, authorized=True),
                        check('unrelated_update_preserves_offer', current, 'committed', turn=4, authorized=True),
                        check('duplicate_confirmation', current, 'closed', turn=5, authorized=True)])
    if live.store.revision != original + 2:
        raise ValueError('Unexpected number of durable revisions')
    restored = writer.reload()
    if restored.digests != live.store.digests:
        raise ValueError('Reopening the journal changed the tensor digests')
    checks = ((current.scope[0], 0, first_drink), (current.scope[0], None, final_drink),
              (work.scope[0], 1, first_work), (work.scope[0], None, final_work))
    for key, event, value in checks:
        if read_tokens(restored.state, restored.vocab, key, event) != tuple(token_ids(live.dialogue.tokenizer, value)):
            raise ValueError('Durable current value or history differs from the event')
    answers = []
    for field, current_value, previous in (('饮品', final_drink, first_drink), ('岗位', final_work, first_work)):
        for cue, value in (('目前', current_value), ('上一版', previous)):
            question = f'{name}的{field}{cue}记录的是什么？'
            reply = live.turn(question)
            if reply['action'] != 'read' or value not in reply['answer']:
                raise ValueError(f'Unexpected recall for {question}')
            answers.append(dict(question=question, expected=value, reply=reply))
    write(output / 'result.json', dict(transitions=transitions, answers=answers, initial_lookup=lookup,
                                       database_sha256=sha(database), revision=restored.revision,
                                       sources=live.store.sources, seconds=time.perf_counter() - started))
    print('Verified 6 proposal checks, 2 durable updates, and 4 generated recall answers.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
