"""Diagnose whether native memory evidence reaches Chinese token output.

The experiment keeps the DeepSeek/SPORA parent checkpoint and temporary memory
state fixed while comparing no memory, the correct address, a wrong address,
and an unregistered address.  It is a research diagnostic; it never writes a
checkpoint or the real individual state.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from scripts.deepseek_semantic_value_pilot import WORDS
from scripts.deepseek_spora_boundary_runtime_pilot import ENROLLMENTS
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import _memory_args
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.growing import query
from spora.internal_memory import observe_sourced
from spora.language_training import frozen_digest


OUTPUT = ROOT / 'runs/deepseek-spora-readout-four-conditions-20261127.json'
FILLER = ('窗边有一本书，桌旁有一盏灯。清晨路边的树叶轻轻摇动。'
          '图书馆有人整理书架，公园里有人缓慢散步。')
PERSONS = (0, 1)
CURRENT_VALUES = (7, 4)
MAX_NEW = 24


def clean(answer):
    return answer.strip().rstrip('。.!！?？,，;；:： ').strip()


def exact(answer, expected):
    return clean(answer) == expected


def generate(decoder, tokenizer, inputs, spec, *, evidence=None):
    kwargs = {
        **inputs,
        **spec,
        'use_cache': True,
        'max_new_tokens': MAX_NEW,
        'do_sample': False,
        'pad_token_id': tokenizer.pad_token_id,
        'eos_token_id': tokenizer.eos_token_id,
    }
    if evidence is not None:
        kwargs['memory_output_logits'] = evidence
    with torch.inference_mode():
        output = decoder.generate(**kwargs)
    tail = output[0, inputs['input_ids'].shape[1]:].tolist()
    return {
        'answer': tokenizer.decode(tail, skip_special_tokens=True).strip(),
        'token_ids': tail,
    }


def write_state(organism):
    state = fresh_controlled_state(organism)
    values_by_key = {key: value for key, value in zip(
        (row[0] for row in ENROLLMENTS),
        (row[2] for row in ENROLLMENTS),
    )}
    for person, value in zip(PERSONS, CURRENT_VALUES):
        values_by_key[ENROLLMENTS[person][0]] = value
    for key, value in values_by_key.items():
        state, decision = observe_sourced(organism, state, key, value, 'direct', 1.0)
        if not decision['current_write']:
            raise ValueError(f'Controlled memory write rejected for key {key}')
    unused_key = max(values_by_key) + 1
    if unused_key >= organism.config.key_count:
        raise ValueError('No unregistered key available for the diagnostic')
    return state, unused_key


def evidence_for(organism, state, key, event_time=0):
    device = next(organism.parameters()).device
    keys = torch.tensor([key], dtype=torch.long, device=device)
    modes = torch.zeros_like(keys)
    times = torch.full_like(keys, event_time)
    with torch.inference_mode():
        logits = query(organism, state, keys, modes, times)
    if logits.shape != (1, organism.config.value_count) or not bool(torch.isfinite(logits).all()):
        raise ValueError('Invalid finite memory evidence')
    return logits


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    checkpoint_sha = sha(runtime.CHECKPOINT)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Base digest mismatch')
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    tokenizer = runtime.AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    with tempfile.TemporaryDirectory() as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'unused.pt'
        chat = runtime.load_chat(base_loader=lambda: load_full_streamed(skip_replaced=(6, 12)))
        decoder = chat.decoder.eval()
        organism = chat.organism
        original_digest = frozen_digest(organism, chat.state)
        state, unused_key = write_state(organism)
        state_digest = frozen_digest(organism, state)
        rows = []
        for person in PERSONS:
            key, name, _ = ENROLLMENTS[person]
            target = CURRENT_VALUES[PERSONS.index(person)]
            wrong_person = PERSONS[1 - PERSONS.index(person)]
            wrong_key = ENROLLMENTS[wrong_person][0]
            question = f'{name}现在喜欢哪种饮料？'
            inputs = closed_think_inputs(tokenizer, FILLER * 3 + question, 'cuda')
            specs = {
                'correct': _memory_args(organism, state, {'key': key, 'intent': 'current'}),
                'wrong': _memory_args(organism, state, {'key': wrong_key, 'intent': 'current'}),
                'unregistered': _memory_args(organism, state, {'key': unused_key, 'intent': 'current'}),
            }
            evidences = {
                'correct': evidence_for(organism, state, key),
                'wrong': evidence_for(organism, state, wrong_key),
                'unregistered': evidence_for(organism, state, unused_key),
            }
            outputs = {
                'no_memory': generate(decoder, tokenizer, inputs, {}),
                'correct_read_only': generate(decoder, tokenizer, inputs, specs['correct']),
                'correct_memory_output': generate(
                    decoder, tokenizer, inputs, specs['correct'], evidence=evidences['correct']),
                'wrong_memory_output': generate(
                    decoder, tokenizer, inputs, specs['wrong'], evidence=evidences['wrong']),
                'unregistered_memory_output': generate(
                    decoder, tokenizer, inputs, specs['unregistered'],
                    evidence=evidences['unregistered']),
            }
            row = {
                'person': name,
                'key': key,
                'wrong_key': wrong_key,
                'unregistered_key': unused_key,
                'question': question,
                'expected_word': WORDS[target],
                'native_values': {
                    label: int(logits.argmax(-1)[0])
                    for label, logits in evidences.items()
                },
                'answers': outputs,
                'exact': {
                    label: exact(value['answer'], WORDS[target])
                    for label, value in outputs.items()
                },
            }
            rows.append(row)
            print(json.dumps({
                'completed': len(rows),
                'person': name,
                'expected': WORDS[target],
                'exact': row['exact'],
                'native_values': row['native_values'],
            }, ensure_ascii=False), flush=True)
        if frozen_digest(organism, state) != state_digest:
            raise ValueError('Temporary memory changed during generation')
        if frozen_digest(organism, chat.state) != original_digest:
            raise ValueError('Original individual changed during generation')
    if sha(runtime.CHECKPOINT) != checkpoint_sha or sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Protected source changed')
    labels = tuple(rows[0]['exact']) if rows else ()
    summary = {
        'cases': len(rows),
        **{label: sum(row['exact'][label] for row in rows) for label in labels},
        'native_correct': sum(
            row['native_values']['correct'] == WORDS.index(row['expected_word'])
            for row in rows
        ),
    }
    report = {
        'status': 'memory_to_chinese_output_four_condition_diagnostic',
        'summary': summary,
        'rows': rows,
        'source_checkpoint_sha256': checkpoint_sha,
        'base_sha256': WEIGHT_SHA,
        'seconds': time.perf_counter() - started,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'Addresses, writes, question mode and target values are supplied by the diagnostic.',
            'Wrong and unregistered conditions test output safety, not natural-language routing.',
            'Two authored current-value questions do not measure open-domain conversation.',
            'Exact short-answer scoring can undercount semantically valid longer answers.',
            'No formal checkpoint or real individual memory was modified.',
        ],
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
