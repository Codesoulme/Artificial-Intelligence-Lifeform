"""Exercise explicit writes across memory pages and measure live revision cost."""

import argparse
from collections import defaultdict
import statistics
import time
from pathlib import Path

from audit_awake_open_vocab_history import token_ids
from deepseek_output_aligned_memory import read, sha, torch, write
from spora.research_open_vocab_dialogue import read_tokens
from spora.research_open_vocab_store import OpenVocabularyStore
from spora_open_vocab_live import LiveDialogue, open_live


TARGET = ('卓听兰', '饮品', 'drink')
SUBJECTS = (TARGET, ('卓听兰', '岗位', 'work'), ('岑星遥', '饮品', 'drink'), ('岑星遥', '会合地点', 'place'),
            ('莫素凝', '饮品', 'drink'), ('莫素凝', '岗位', 'work'), ('常聆川', '会合地点', 'place'),
            ('丁语珊', '饮品', 'drink'), ('季临庭', '岗位', 'work'), ('梅天航', '会合地点', 'place'),
            ('书少渊', '饮品', 'drink'), ('谭云笙', '会合地点', 'place'))
STEMS = {'drink': ('山杏冰茶', '青枣米露', '薄荷红茶', '蜜梨苏打'),
         'work': ('票务巡查员', '水文标尺员', '灯具调试员', '设备检修工'),
         'place': ('栀子路口', '白堤仓房', '东渠观景台', '芦竹旧栈桥')}
WRITES = 74


def workload():
    for i in range(WRITES):
        person = TARGET if i % 3 == 0 else SUBJECTS[1 + (i - i // 3 - 1) % (len(SUBJECTS) - 1)]
        name, label, field = person
        value = STEMS[field][i % len(STEMS[field])] + str(300 + i)
        yield name, label, field, value


def perform(live):
    progress, recorded = [], defaultdict(list)
    for name, label, _ in SUBJECTS:
        result = live.turn(f'/登记 {name} {label}')
        if result['action'] != 'registered':
            raise ValueError(f'Could not initialize workload registry: {result}')
    for name, label, field, value in workload():
        key = name, field
        correction = bool(recorded[key])
        command = f'/更正 {name}的{label}改为{value}' if correction else f'/记住 {name}的{label}是{value}'
        before = len(live.store.state.owners)
        tick = time.perf_counter()
        result = live.turn(command)
        elapsed = time.perf_counter() - tick
        progress.append(dict(index=before, command=command, result=result, seconds=elapsed,
                             pages=len(live.store.state.pages)))
        if result['action'] not in ('written', 'corrected'):
            print(f'Write {before} stopped: {result}', flush=True)
            break
        recorded[key].append((result['event'], value))
        if (before + 1) % 8 == 0 or before in (15, 16, 63, 64, WRITES - 1):
            print(f'Committed {before + 1}/{WRITES} observations over {len(live.store.state.pages)} pages', flush=True)
    return progress, recorded


def check(live, recorded):
    names = {(row['name'], row['field']): row['key'] for row in live.store.registry}
    storage, answers = [], []
    for identity in sorted(recorded):
        key = names[identity]
        versions = recorded[identity]
        for event, value in [*versions, (None, versions[-1][1])]:
            expected = tuple(token_ids(live.dialogue.tokenizer, value))
            found = read_tokens(live.store.state, live.store.vocab, key, event)
            storage.append(dict(key=key, event=event, correct=found == expected))
        if identity not in [(name, field) for name, _, field in SUBJECTS[:3]] or len(versions) < 2:
            continue
        name, field = identity
        label = next(item[1] for item in SUBJECTS if (item[0], item[2]) == identity)
        cases = [('目前', None, versions[-1][1]), ('首版', *versions[0]), ('上一版', *versions[-2])]
        if len(versions) >= 17:
            cases.append(('第十七版', *versions[16]))
        for cue, event, value in cases:
            question = f'{name}的{label}{cue}记录的是什么？'
            result = live.turn(question)
            matched = result['action'] == 'read' and result['event'] == event and value in result['answer']
            answers.append(dict(question=question, event=event, value=value, matched=matched, output=result))
    return storage, answers


def summarize(progress):
    result = {}
    count = 0
    for row in progress:
        if row['result']['action'] not in ('written', 'corrected'):
            continue
        phase = str(row['pages'])
        result.setdefault(phase, []).append(row)
        count += 1
    return dict(committed=count, pages={p: {'writes': len(rows),
                                            'median_seconds': statistics.median(r['seconds'] for r in rows),
                                            'max_seconds': max(r['seconds'] for r in rows),
                                            'bytes_per_write': sorted({r['result']['tensor_bytes_written'] for r in rows})}
                                        for p, rows in result.items()},
                tensor_bytes_total=sum(row['result']['tensor_bytes_written'] for rows in result.values() for row in rows))


def main(output, verify, legacy, journal):
    if not verify and output.exists():
        raise FileExistsError(output)
    destination = output / ('reload.json' if verify else 'result.json')
    if destination.exists():
        raise FileExistsError(destination)
    started = time.perf_counter()
    database = output / 'individual.sqlite3'
    live = open_live(database, init=not verify, journal=journal)
    if verify:
        earlier = read(output / 'result.json')
        if sha(database) != earlier['database_sha256']:
            raise ValueError('The write workload checkpoint changed')
        recorded = {tuple(key): list(map(tuple, rows)) for key, rows in earlier['recorded']}
        storage, answers = check(live, recorded)
        if storage != earlier['storage'] or answers != earlier['answers'] or sha(database) != earlier['database_sha256']:
            raise ValueError('Restart changed durable reads')
        result = dict(storage=storage, answers=answers)
        if legacy is not None:
            old_path = legacy / 'individual.sqlite3'
            old_report = read(legacy / 'result.json')
            if sha(old_path) != old_report['database_sha256']:
                raise ValueError('Legacy database changed')
            source = live.store
            old = OpenVocabularyStore(old_path, source.organism, source.vocab, source.sources, source.codec_seed)
            tick = time.perf_counter()
            old.reload()
            migrated_in_memory = LiveDialogue(live.dialogue, old)
            load_seconds = time.perf_counter() - tick
            original_recorded = {tuple(key): list(map(tuple, versions)) for key, versions in old_report['recorded']}
            old_storage, old_answers = check(migrated_in_memory, original_recorded)
            if old_storage != storage or old_answers != answers or sha(old_path) != old_report['database_sha256']:
                raise ValueError('Legacy history compatibility changed the content or disk state')
            if (old.state.owners != source.state.owners or len(old.state.pages) != len(source.state.pages)
                    or not torch.equal(old.state.current, source.state.current)
                    or not all(torch.equal(a, b) for left, right in zip(old.state.pages, source.state.pages, strict=True)
                               for a, b in zip(left, right, strict=True))):
                raise ValueError('Replayed state differs from the dense reference')
            result['legacy'] = dict(database_sha256=sha(old_path), load_seconds=load_seconds,
                                    answers_correct=sum(r['matched'] for r in old_answers), answers_total=len(old_answers),
                                    identical_native_tensors=True)
        result['seconds'] = time.perf_counter() - started
        write(destination, result)
        print('Reproduced', len(storage), 'stored versions and', len(answers), 'replies', flush=True)
        return
    progress, recorded = perform(live)
    storage, answers = check(live, recorded)
    summary = summarize(progress)
    summary.update(storage_correct=sum(row['correct'] for row in storage), storage_total=len(storage),
                   answers_correct=sum(row['matched'] for row in answers), answers_total=len(answers),
                   max_history=max((len(rows) for rows in recorded.values()), default=0))
    write(destination, dict(progress=progress, storage=storage, answers=answers, summary=summary,
                            recorded=list(recorded.items()), database_sha256=sha(database),
                            database_bytes=database.stat().st_size, seconds=time.perf_counter() - started))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--legacy', type=Path, help='Also verify the original database without writing to it')
    parser.add_argument('--journal', action='store_true', help='Create a database with the replay journal')
    args = parser.parse_args()
    if args.legacy and not args.verify:
        parser.error('--legacy requires --verify')
    if args.journal and args.verify:
        parser.error('--journal is only used when creating a database')
    main(args.output, args.verify, args.legacy, args.journal)
