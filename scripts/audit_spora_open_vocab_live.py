"""Verify multi-field observations, rollback, and a restarted conversation."""

import argparse
import time
from pathlib import Path

from audit_awake_open_vocab_history import token_ids
from deepseek_output_aligned_memory import read, sha, write
from spora.durable import RevisionConflict
from spora.research_open_vocab_store import OpenVocabularyStore
from spora_open_vocab_live import open_live


COMMANDS = (
    ('/登记 卓听兰 饮品', 'registered'),
    ('/登记 卓听兰 岗位', 'registered'),
    ('/登记 岑星遥 饮品', 'registered'),
    ('/记住 卓听兰的饮品是青柠雪梨茶', 'written'),
    ('/记住 卓听兰的岗位是旧塔仪表巡检员', 'written'),
    ('/记住 岑星遥的饮品是杏花气泡饮', 'written'),
    ('/更正 卓听兰的饮品改为松针蜜桃饮', 'corrected'),
    ('/更正 卓听兰的岗位改为河闸标尺测量员', 'corrected'),
    ('/更正 卓听兰的岗位改为河闸标尺测量员', 'unchanged'),
    ('/记住 卓听兰的岗位是夜间调度员', 'rejected'),
    ('/更正 岑星遥的岗位改为夜间调度员', 'rejected'),
    ('/更正 卓听兰的饮品改为可能是山楂水', 'rejected'),
    ('/登记 卓听兰青 岗位', 'rejected'),
)

QUERIES = (
    ('卓听兰的饮品目前记录的是什么？', '银耳桂花露', None),
    ('卓听兰的饮品首版是什么？', '青柠雪梨茶', 0),
    ('卓听兰的饮品上一版是什么？', '松针蜜桃饮', 3),
    ('卓听兰的岗位现行值是什么？', '河闸标尺测量员', None),
    ('卓听兰的岗位首版记录的是什么？', '旧塔仪表巡检员', 1),
    ('岑星遥的饮品目前记录的是什么？', '杏花气泡饮', None),
)


class InjectedFailure(RuntimeError):
    pass


def query(live):
    rows = []
    for text, value, event in QUERIES:
        actual = live.turn(text)
        hit = actual['action'] == 'read' and actual['event'] == event and value in actual['answer']
        if not hit:
            raise ValueError(f'Incorrect persisted read for {text}: {actual}')
        rows.append(dict(question=text, expected=value, result=actual))
    return rows


def apply(live):
    trace = []
    for text, expected in COMMANDS:
        before = live.store.revision
        result = live.turn(text)
        if result['action'] != expected:
            raise ValueError(f'Unexpected decision on {text}: {result}')
        if expected in ('rejected', 'unchanged') and live.store.revision != before:
            raise ValueError('Rejected or repeated write changed revision')
        trace.append(dict(command=text, result=result))
    return trace


def failure_and_staleness(live):
    source = live.store
    contender = OpenVocabularyStore(source.path, source.organism, source.vocab, source.sources,
                                    source.codec_seed).reload()
    baseline = (source.revision, len(source.state.owners), dict(source.digests))
    pending = live.turn('卓听兰的饮品档案里登记了什么？')
    if pending['action'] != 'clarify':
        raise ValueError('Expected a pending lookup before the other session writes')

    def fail_before_commit():
        raise InjectedFailure('after staging tensors and metadata')

    try:
        contender.write('卓听兰', 'drink', token_ids(live.dialogue.tokenizer, '西柚冷焙茶'),
                        correction=True, hook=fail_before_commit)
    except InjectedFailure:
        pass
    else:
        raise ValueError('Injected failure did not occur')
    contender.reload()
    if (contender.revision, len(contender.state.owners), contender.digests) != baseline:
        raise ValueError('The rolled back write entered the database')
    new = contender.write('卓听兰', 'drink', token_ids(live.dialogue.tokenizer, '银耳桂花露'), correction=True)
    try:
        source.write('卓听兰', 'drink', token_ids(live.dialogue.tokenizer, '白桃花茶'), correction=True)
    except RevisionConflict:
        pass
    else:
        raise ValueError('A stale writer modified the new revision')
    response = live.turn('上一版')
    if response['action'] != 'abstain' or live.store.revision != new['revision'] or live.session.pending is not None:
        raise ValueError('A pending request crossed a revision change')
    return dict(rollback=True, stale_write_rejected=True, earlier_pending=pending, after_reload=response,
                refreshed_revision=new['revision'], committed=new)


def main(output, verify):
    started = time.perf_counter()
    database = output / 'individual.sqlite3'
    if not verify and output.exists():
        raise FileExistsError(output)
    if verify and (output / 'reload.json').exists():
        raise FileExistsError(output / 'reload.json')
    print('Loading frozen DeepSeek and memory store', flush=True)
    live = open_live(database, init=not verify)
    if verify:
        baseline = read(output / 'result.json')
        rows = query(live)
        if rows != baseline['queries'] or sha(database) != baseline['database_sha256']:
            raise ValueError('Reload did not reproduce the durable model output')
        write(output / 'reload.json', dict(queries=rows, revision=live.store.revision,
                                         sha256=sha(database), seconds=time.perf_counter() - started))
        print(f'Independent restart reproduced {len(rows)} replies', flush=True)
        return
    trace = apply(live)
    print(f'Scored {len(trace)} interactive write commands', flush=True)
    rollback = failure_and_staleness(live)
    rows = query(live)
    write(output / 'result.json', dict(commands=trace, fault_check=rollback, queries=rows,
          database_sha256=sha(database), database_bytes=database.stat().st_size, revision=live.store.revision,
          event_count=len(live.store.state.owners), seconds=time.perf_counter() - started))
    print(f'{len(rows)} current and historical facts correct at revision {live.store.revision}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    main(args.output, args.verify)
