"""Exercise clarification, branch cancellation, and phrased replies through the chat runtime."""

import argparse
import time
from pathlib import Path

from audit_awake_open_vocab_dialogue import DialogueSession, FIELDS, FORMS, assess, load_dialogue
from audit_awake_open_vocab_history import VALUES
from deepseek_output_aligned_memory import read, sha, write
from train_awake_open_vocab_sentence import HELD_FORMS


def versions(dialogue, key):
    return [time for time, owner in enumerate(dialogue.memory.owners) if owner == key]


def read_correct(result, key, event, value):
    return result['action'] == 'read' and result['key'] == key and result['event'] == event and value in result['answer']


def clarify(dialogue):
    rows = []
    for key, name, field, values in VALUES:
        events = versions(dialogue, key)
        question = f'请问{name}的{FIELDS[field]}在档案里怎么登记的？请说清楚。'
        for reply, version in (('首版', 0), ('上一版', 1), ('现用版', 2)):
            session = DialogueSession(dialogue)
            first = session.turn(question)
            result = session.turn(reply)
            target = None if version == 2 else events[version]
            attained = read_correct(result, key, target, values[version])
            rows.append(dict(question=question, reply=reply, first=first, result=result, matched=attained,
                             contains_any_value=any(value in first['answer'] for value in values),
                             pending_consumed=session.pending is None))
        print('Compared clarification branches for', key, flush=True)
    return rows


def evaluate_boundaries(dialogue):
    first_key, first_name, first_field, _ = VALUES[0]
    other_key, other_name, other_field, other_values = VALUES[2]
    ambiguous = f'{first_name}的{FIELDS[first_field]}登记的是什么？请说明一下。'
    switch_to = f'{other_name}的{FIELDS[other_field]}当前登记为哪项？'
    disjunction = f'{first_name}的{FIELDS[first_field]}按首版还是当前版？'
    conditions = (
        ('cancel_then_short', (ambiguous, '算了', '上一版'), ('clarify', 'cancel', 'abstain')),
        ('irrelevant_then_short', (ambiguous, '请给我写一句晚安问候。', '首版'),
         ('clarify', 'ordinary', 'abstain')),
        ('switch_entity', (ambiguous, switch_to, '上一版'), ('clarify', 'read', 'abstain')),
        ('unoffered_choice', (disjunction, '上一版', '首版'), ('clarify', 'abstain', 'abstain')),
        ('unknown_name', (f'林{first_name}的{FIELDS[first_field]}登记什么？', '首版'), ('abstain', 'abstain')),
        ('quoted_lookup', (f'改写「{first_name}的{FIELDS[first_field]}登记什么」这句。', '首版'), ('ordinary', 'abstain')),
        ('unsupported_date', (f'{first_name}的{FIELDS[first_field]}在2026年11月2日登记什么？', '上一版'),
         ('abstain', 'abstain')),
        ('normal_field_discussion', (f'{first_name}的{FIELDS[first_field]}太甜会影响睡眠吗？', '上一版'),
         ('abstain', 'abstain')),
    )
    rows = []
    for name, queries, expected in conditions:
        session = DialogueSession(dialogue)
        turns = [session.turn(question) for question in queries]
        passed = [turn['action'] for turn in turns] == list(expected)
        if name == 'switch_entity':
            passed = passed and read_correct(turns[1], other_key, None, other_values[-1])
        if name == 'unoffered_choice':
            passed = passed and '现用前一版' not in turns[0]['answer'] and '最初登记版' in turns[0]['answer']
        rows.append(dict(name=name, queries=queries, expected=expected, turns=turns, passed=passed))
    return rows


def evaluate_phases(dialogue, *, regression=False):
    rows = []
    for key, name, field, values in VALUES:
        text_field = FIELDS[field]
        first, _, second_change = versions(dialogue, key)
        fresh = (
            (f'关于{name}的{text_field}，首版到底记了什么？请写成一句。', first, 0, False),
            (f'{name}的{text_field}在第二次更正后是什么？说成完整一句。', second_change, 2, False),
            (f'{name}的{text_field}目前是什么？只报名称。', None, 2, True),
        )
        if regression:
            recorded = versions(dialogue, key)
            queries = [(form.format(name=name, field=text_field), None if slot == -1 else recorded[slot], slot, short)
                       for slot, short, form in HELD_FORMS]
        else:
            queries = fresh
        for form, event, slot, short in queries:
            # Keep the same memory event for both decoding paths.
            value = values[slot]
            competitors = [r for r in values if r != value]
            a = dialogue.response(form, key, event, phased=False)
            b = dialogue.response(form, key, event, phased=True)
            rows.append(dict(key=key, event=event, question=form, short=short, value=value, loose=a, phased=b,
                             loose_score=assess(a, value, competitors, dialogue.tokenizer.eos_token_id),
                             phased_score=assess(b, value, competitors, dialogue.tokenizer.eos_token_id)))
    return rows


def replay_spoken_failures(dialogue):
    original, rows = FORMS[-1][1], []
    for key, name, field, facts in VALUES:
        question = original.format(name=name, field=FIELDS[field])
        session = DialogueSession(dialogue)
        first = session.turn(question)
        answer = session.turn('上一版')
        correct = first['action'] == 'clarify' and read_correct(answer, key, versions(dialogue, key)[1], facts[1])
        rows.append(dict(first=first, answer=answer, matched=correct))
    return rows


def main(output, memory, catalog, sentence_head, boundaries_only):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    setup = read(catalog)
    dialogue, sources, source_hash = load_dialogue(memory, setup['registry'], sentence_head, phased=True,
                                                   expected_memory_hash=setup['memory_sha256'])
    if boundaries_only:
        boundaries = evaluate_boundaries(dialogue)
        passed = sum(row['passed'] for row in boundaries)
        output.mkdir(parents=True)
        write(output / 'result.json', dict(memory_sha256=source_hash, boundaries=boundaries, passed=passed,
              total=len(boundaries), seconds=time.perf_counter() - started))
        print(f'Boundary sequences passed: {passed}/{len(boundaries)}', flush=True)
        return
    clarifications = clarify(dialogue)
    boundaries = evaluate_boundaries(dialogue)
    phases = evaluate_phases(dialogue)
    regression = evaluate_phases(dialogue, regression=True)
    spoken = replay_spoken_failures(dialogue)
    sentences = [row for row in phases if not row['short']]
    short = [row for row in phases if row['short']]
    result = {'clarification_branches': len(clarifications), 'clarifications_matching': sum(r['matched'] for r in clarifications),
              'clarifications_leaking_values': sum(r['contains_any_value'] for r in clarifications),
              'pending_consumed': sum(r['pending_consumed'] for r in clarifications),
              'negative_sequences_passed': sum(r['passed'] for r in boundaries), 'negative_sequences': len(boundaries),
              'sentences': len(sentences), 'loose_sentences': sum(r['loose_score']['one_sentence'] for r in sentences),
              'phased_sentences': sum(r['phased_score']['one_sentence'] for r in sentences),
              'phased_all_values': sum(r['phased_score']['full'] for r in phases),
              'loose_all_values': sum(r['loose_score']['full'] for r in phases),
              'short_equal': sum(r['loose']['token_ids'] == r['phased']['token_ids'] for r in short),
              'phased_stale': sum(r['phased_score']['stale'] for r in phases)}
    result.update(regression_loose=sum(r['loose_score']['one_sentence'] for r in regression if not r['short']),
                  regression_phased=sum(r['phased_score']['one_sentence'] for r in regression if not r['short']),
                  regression_short_equal=sum(r['loose']['token_ids'] == r['phased']['token_ids']
                                             for r in regression if r['short']),
                  spoken_recovered=sum(r['matched'] for r in spoken))
    if sha(memory) != source_hash:
        raise ValueError('Memory checkpoint changed during read-only dialogues')
    output.mkdir(parents=True)
    write(output / 'result.json', dict(sources=sources, memory_sha256=source_hash, head_sha256=sha(sentence_head),
          clarifications=clarifications, boundaries=boundaries, phases=phases, result=result,
          regression=regression, spoken=spoken,
          seconds=time.perf_counter() - started))
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--memory', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--sentence-head', type=Path, required=True)
    parser.add_argument('--boundaries-only', action='store_true')
    args = parser.parse_args()
    main(args.output, args.memory, args.catalog, args.sentence_head, args.boundaries_only)
