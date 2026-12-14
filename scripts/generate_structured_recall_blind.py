"""Generate a blind paraphrase candidate set with a local Qwen model."""

import argparse
import json
import re
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spora.structured_recall import identity_matches


DEFAULT_MODEL = ROOT / 'runs/open-base-qwen2.5-0.5b-7ae5576'


def parse_questions(text):
    matches = re.findall(r'\[[\s\S]*?\]', text)
    if matches:
        try:
            value = json.loads(matches[-1])
            if isinstance(value, list) and all(
                isinstance(item, str) for item in value
            ):
                return value
        except json.JSONDecodeError:
            pass
    object_match = re.search(r'\{[\s\S]*?\}', text)
    if object_match:
        try:
            value = json.loads(object_match.group())
            if isinstance(value, dict):
                if isinstance(value.get('question'), str):
                    return [value['question']]
                if isinstance(value.get('questions'), list) and all(
                    isinstance(item, str)
                    for item in value['questions']
                ):
                    return value['questions']
        except json.JSONDecodeError:
            pass
    questions = []
    for line in text.splitlines():
        line = re.sub(r'^\s*(?:[-*]|\d+[.)])\s*', '', line).strip()
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        if line.endswith('？') or line.endswith('?'):
            questions.append(line)
    return questions


def canonicalize_question(question, identity):
    question = question.strip()
    prefixes = (
        ('请问你', f'请问{identity}'),
        ('请问您', f'请问{identity}'),
        ('你', identity),
        ('您', identity),
        ('他', identity),
        ('她', identity),
    )
    for prefix, replacement in prefixes:
        if question.startswith(prefix):
            return replacement + question[len(prefix):]
    return question


def relation_content_valid(question, relation):
    terms = {
        'drink_preference': ('喝', '饮品', '饮料'),
        'residence': ('住', '居住', '生活在', '家', '城市', '地方'),
        'occupation': ('工作', '职业', '上班', '做什么'),
        'age': ('年龄', '几岁', '多大', '岁'),
    }
    return any(
        term in question
        for term in terms.get(relation, ())
    )


def generate(args):
    source = json.loads(
        Path(args.source).read_text(encoding='utf-8')
    )
    model_path = Path(args.model).resolve()
    if not model_path.is_dir():
        raise ValueError('Blind paraphrase generator model is unavailable')
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to(args.device).eval()
    generated = []
    raw = []
    for record in source['records']:
        prompt = (
            '只输出一个 JSON 字符串数组，不要解释。'
            f"身份：{record['identity']}。"
            f"事实：{record['fact']}。"
            '请生成4个不同、自然、口语化的中文问题，'
            '询问这个身份在该事实上的情况。'
            '不要直接复述完整事实，不要回答问题。'
        )
        messages = [
            {
                'role': 'system',
                'content': '你只生成中文问题，不提供答案。',
            },
            {'role': 'user', 'content': prompt},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(
            text,
            return_tensors='pt',
            add_special_tokens=False,
        ).to(args.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            output[0, inputs['input_ids'].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        candidates = parse_questions(answer)
        accepted = []
        for candidate in candidates:
            candidate = canonicalize_question(
                candidate,
                record['identity'],
            )
            if (
                candidate
                and candidate not in accepted
                and identity_matches(candidate, record['identity'])
                and record['fact'] not in candidate
                and relation_content_valid(candidate, record['relation'])
            ):
                accepted.append(candidate)
        if len(accepted) < args.min_questions:
            raise ValueError(
                'Too few accepted questions: ' + json.dumps({
                    'identity': record['identity'],
                    'answer': answer,
                    'parsed': candidates,
                    'accepted': accepted,
                }, ensure_ascii=True)
            )
        raw.append({
            'record': record,
            'prompt': prompt,
            'answer': answer,
            'accepted': accepted,
        })
        generated.extend({
            'question': question,
            'expected_key': record['key'],
            'kind': 'positive_blind_qwen',
        } for question in accepted)
    negatives = [
        row for row in source['cases']
        if row['expected_key'] is None
    ]
    dataset = {
        'format': 'spora-structured-recall-paraphrase-v1',
        'records': source['records'],
        'cases': generated + negatives,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    args.raw_output.write_text(
        json.dumps({
            'format': 'spora-structured-recall-blind-raw-v1',
            'generator': str(model_path),
            'rows': raw,
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'records': len(source['records']),
        'generated_questions': len(generated),
        'negative_questions': len(negatives),
        'output': str(args.output),
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--model',
        type=Path,
        default=DEFAULT_MODEL,
    )
    parser.add_argument(
        '--source',
        type=Path,
        default=(
            ROOT
            / 'data/spora-structured-recall-paraphrase-v1.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/spora-structured-recall-blind-candidate-v1.json'
        ),
    )
    parser.add_argument(
        '--raw-output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/spora-structured-recall-blind-raw-v1.json'
        ),
    )
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--max-new-tokens', type=int, default=180)
    parser.add_argument('--min-questions', type=int, default=1)
    args = parser.parse_args()
    if (
        not 1 <= args.max_new_tokens <= 512
        or not 1 <= args.min_questions <= 4
    ):
        parser.error('Generation settings are invalid')
    generate(args)
