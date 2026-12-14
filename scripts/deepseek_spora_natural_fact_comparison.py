"""Compare original and experimental models on oracle-selected natural facts.

The memory conditions receive value-token spans and relevant slots from the
experiment. The context baseline sees the fact in its prompt; it is not a
persistent-memory system and is included only as a language-use reference.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_adaptive_stop_pilot import SOURCE
from scripts.deepseek_spora_attentive_sequence_reload import load_nonbase
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_output_aware_writer import norm_vectors
from spora.research_attentive_semantic_head import AttentiveSemanticHead, use_attentive_slots
from spora.semantic_text_writer import TextSemanticWriter, value_positions, value_positions_retokenized

ORIGINAL_HEAD = ROOT / 'runs/deepseek-spora-attentive-count-aware-20261116'
JOINT = ROOT / 'runs/deepseek-spora-attentive-joint-20261116'
OUT = ROOT / 'runs/deepseek-spora-natural-fact-comparison-20261116.json'
CASES = (
    ('小薇', 'drink', '橙汁', '牛奶'),
    ('阿澈', 'drink', '柠檬水', '绿茶'),
    ('小芮', 'drink', '豆浆', '咖啡'),
    ('阿禾', 'drink', '酸奶', '矿泉水'),
    ('小敏', 'city', '杭州', '北京'),
    ('阿舟', 'city', '成都', '上海'),
    ('小乐', 'city', '武汉', '南京'),
    ('阿若', 'city', '深圳', '广州'),
)
UNSEEN_CASES = (
    ('小岑', 'fruit', '苹果', '香蕉'),
    ('阿楠', 'fruit', '芒果', '葡萄'),
    ('小茵', 'fruit', '西瓜', '草莓'),
    ('阿诺', 'fruit', '梨子', '橘子'),
)
NEW_CASES = (
    ('小雅', 'drink', '花茶', '可乐'),
    ('阿泽', 'drink', '红茶', '咖啡'),
    ('小伊', 'drink', '果汁', '牛奶'),
    ('阿米', 'drink', '汽水', '豆浆'),
    ('小玲', 'city', '苏州', '长沙'),
    ('阿渝', 'city', '重庆', '厦门'),
    ('小童', 'city', '青岛', '西安'),
    ('阿远', 'city', '昆明', '天津'),
    ('小倩', 'fruit', '菠萝', '草莓'),
    ('阿彤', 'fruit', '荔枝', '芒果'),
    ('小凯', 'fruit', '樱桃', '西瓜'),
    ('阿琪', 'fruit', '桃子', '苹果'),
)
RELATIONS = {'drink': ('{name}喜欢喝{value}。', '{name}喜欢喝什么？'),
             'city': ('{name}住在{value}。', '{name}住在哪里？'),
             'fruit': ('{name}最喜欢的水果是{value}。', '{name}最喜欢的水果是什么？')}


def main(output=OUT, retokenize=False, joint_dir=JOINT, unseen_relation=False, joint_gain=None, new_cases=False):
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'original_writer': SOURCE / 'writer.pt',
             'original_head': ORIGINAL_HEAD / 'attentive-head.pt',
             'joint_writer': joint_dir / 'writer.pt', 'joint_head': joint_dir / 'attentive-head.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA:
        raise ValueError('Unexpected base weight')
    saved = {key: torch.load(path, map_location='cpu', weights_only=True)
             for key, path in paths.items() if key in ('original_writer', 'original_head', 'joint_writer', 'joint_head')}
    for label in ('original', 'joint'):
        head, writer = saved[f'{label}_head'], saved[f'{label}_writer']
        if (head['writer_sha256'] != hashes[f'{label}_writer'] or head['base_sha256'] != hashes['base']
                or head['layer_sha256'] != {'6': hashes['layer6'], '12': hashes['layer12']}):
            raise ValueError('Head binding mismatch')
        if label == 'joint' and writer.get('source_sha256', {}).get('writer') != hashes['original_writer']:
            raise ValueError('Joint writer source mismatch')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    def encode_fact(fact, value):
        try:
            encoded, positions = value_positions(tokenizer, fact, value)
            return encoded, positions, False
        except ValueError:
            if not retokenize:
                raise
            encoded, positions = value_positions_retokenized(tokenizer, fact, value)
            return encoded, positions, True

    cases, skipped = [], []
    selected_cases = NEW_CASES if new_cases else (CASES + UNSEEN_CASES if unseen_relation else CASES)
    for name, relation, value, wrong in selected_cases:
        fact_template, question_template = RELATIONS[relation]
        fact, question = fact_template.format(name=name, value=value), question_template.format(name=name)
        wrong_fact = fact_template.format(name=name, value=wrong)
        try:
            retokenized = {}
            for kind, current_fact, current in (('correct', fact, value), ('wrong', wrong_fact, wrong)):
                _, positions, retokenized[kind] = encode_fact(current_fact, current)
                if not 1 <= len(positions) <= 2:
                    raise ValueError('Unsupported value token count')
        except ValueError as exc:
            skipped.append({'name': name, 'relation': relation, 'value': value, 'wrong': wrong,
                            'reason': str(exc)})
            continue
        cases.append({'name': name, 'relation': relation, 'value': value, 'wrong': wrong,
                      'fact': fact, 'wrong_fact': wrong_fact, 'question': question,
                      'retokenized': retokenized, 'outputs': {}})
    if len(cases) < 4 or {row['relation'] for row in cases} != {row[1] for row in selected_cases}:
        raise ValueError(f'Insufficient aligned cases; skipped: {skipped!r}')
    model = load_full_streamed().eval()

    def generate(prompt):
        inputs = pilot.closed_think_inputs(tokenizer, prompt, 'cuda')
        generated = model.generate(**inputs, use_cache=True, do_sample=False, max_new_tokens=32,
                                   pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        ids = generated[0, inputs['input_ids'].shape[1]:].tolist()
        return {'ids': ids, 'text': tokenizer.decode(ids, skip_special_tokens=True).strip(),
                'ended': bool(ids and ids[-1] == tokenizer.eos_token_id)}

    with torch.inference_mode():
        for row in cases:
            row['outputs']['base_no_fact'] = generate(row['question'])
            row['outputs']['base_with_fact'] = generate(row['fact'] + '\n' + row['question'])
        print(json.dumps({'phase': 'base', 'cases': len(cases)}), flush=True)
        for index in (6, 12):
            model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
        base_head = model.lm_head
        writers, heads = {}, {}
        for label in ('original', 'joint'):
            writers[label] = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
            writers[label].load_state_dict(saved[f'{label}_writer']['state'], strict=True)
            data = saved[f'{label}_head']
            heads[label] = AttentiveSemanticHead(base_head, rank=data['rank'], gain=data['gain'],
                                                  max_slots=data['max_slots'],
                                                  count_aware=data.get('count_aware', False)).to('cuda').eval()
            load_nonbase(heads[label], data['state'])
        if joint_gain is not None:
            if not 0 < joint_gain <= 128:
                raise ValueError('Exploratory gain must be in (0, 128]')
            heads['joint'].gain = joint_gain
        for row in cases:
            model.lm_head = base_head
            row['outputs']['replaced_no_fact'] = generate(row['question'])
            for label in ('original', 'joint'):
                model.lm_head = heads[label]
                for kind in ('correct', 'wrong'):
                    fact = row['fact'] if kind == 'correct' else row['wrong_fact']
                    value = row['value'] if kind == 'correct' else row['wrong']
                    encoded, positions, _ = encode_fact(fact, value)
                    encoded = {key: tensor.to('cuda') for key, tensor in encoded.items()}
                    hidden = model.model(**encoded, output_hidden_states=True, use_cache=False,
                                         return_dict=True).hidden_states[1][0, positions].float()
                    slots = norm_vectors(writers[label](hidden), saved[f'{label}_writer']['train_norm'])
                    with use_attentive_slots(slots):
                        row['outputs'][f'{label}_{kind}'] = generate(row['question'])
            print(json.dumps({'name': row['name'], 'relation': row['relation']}, ensure_ascii=True), flush=True)
    for row in cases:
        for result in row['outputs'].values():
            result['contains_value'] = row['value'] in result['text']
            result['contains_wrong'] = row['wrong'] in result['text']
            expected = tokenizer.encode(row['value'], add_special_tokens=False) + [tokenizer.eos_token_id]
            result['exact_value_and_eos'] = result['ids'] == expected
    summary = {}
    for mode in cases[0]['outputs']:
        summary[mode] = {key: sum(row['outputs'][mode][key] for row in cases)
                         for key in ('contains_value', 'contains_wrong', 'exact_value_and_eos', 'ended')}
    by_relation = {}
    for relation in sorted({row['relation'] for row in cases}):
        selected = [row for row in cases if row['relation'] == relation]
        by_relation[relation] = {'cases': len(selected), **{
            mode: {key: sum(row['outputs'][mode][key] for row in selected)
                   for key in ('contains_value', 'contains_wrong', 'exact_value_and_eos', 'ended')}
            for mode in cases[0]['outputs']}}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    report = {'summary': summary, 'by_relation': by_relation, 'rows': cases, 'skipped': skipped,
              'retokenize_enabled': retokenize, 'unseen_relation_enabled': unseen_relation,
              'new_cases_enabled': new_cases, 'joint_gain_override': joint_gain,
              'source_sha256': hashes,
              'seconds': time.perf_counter() - start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Hand-selected synthetic personal facts; not an independent benchmark.',
                              'Cases with token boundary mismatch or more than two slots were excluded and recorded.',
                              'Optional oracle-boundary retokenization changes the token sequence and may alter hidden states.',
                              'Any gain override was chosen using separate development cases and has not been validated broadly.',
                              'The relevant fact, value span and slot sequence are oracle supplied.',
                              'Context baseline includes the correct fact; other conditions do not.',
                              'Substring presence is a rough diagnostic and may include negation or multiple answers.',
                              'Exact metric requires bare target tokens followed by EOS and can penalize natural wording.',
                              'Wrong-memory intervention is not a conflict-resolution test.',
                              'No memory persistence, autonomous writing, sustained dialogue or language-retention evaluation.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--retokenize', action='store_true')
    parser.add_argument('--joint-dir', type=Path, default=JOINT)
    parser.add_argument('--unseen-relation', action='store_true')
    parser.add_argument('--joint-gain', type=float)
    parser.add_argument('--new-cases', action='store_true')
    args = parser.parse_args()
    main(args.output, args.retokenize, args.joint_dir, args.unseen_relation, args.joint_gain, args.new_cases)
