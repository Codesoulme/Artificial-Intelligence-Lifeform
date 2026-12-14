"""Verify the free-chat runtime manifest without loading the full LLM."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from safetensors import safe_open
from transformers import AutoTokenizer

from spora.provenance import (
    FACTS,
    is_provenance_question,
    provenance_response_intent,
)
from spora.provenance_memory import ProvenanceMemory


DEFAULT_MANIFEST = ROOT / 'configs/spora-free-chat-runtime-v1.json'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_questions(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    questions = []

    def walk(value):
        if isinstance(value, dict):
            if (
                value.get('role') == 'user'
                and isinstance(value.get('content'), str)
            ):
                questions.append(value['content'])
            if isinstance(value.get('scenarios'), list):
                for scenario in value['scenarios']:
                    if isinstance(scenario, dict) and isinstance(
                        scenario.get('turns'),
                        list,
                    ):
                        questions.extend(
                            turn
                            for turn in scenario['turns']
                            if isinstance(turn, str)
                        )
            else:
                for child in value.values():
                    walk(child)
        elif isinstance(value, list):
            if (
                len(value) == 2
                and all(isinstance(part, str) for part in value)
            ):
                questions.append(value[0])
            else:
                for child in value:
                    walk(child)

    walk(payload)
    return list(dict.fromkeys(questions))


def verify(args):
    manifest = json.loads(
        Path(args.manifest).read_text(encoding='utf-8')
    )
    if manifest.get('format') != 'spora-free-chat-runtime-manifest-v1':
        raise ValueError('Unsupported runtime manifest')
    if (
        manifest['runtime'].get('default_value_reflection_policy')
        != 'feedback_only'
        or manifest['runtime'].get('review_memory_debug_only') is not True
        or set(manifest['runtime'].get('trusted_outcome_sources', []))
        != {'user', 'tool', 'runtime'}
    ):
        raise ValueError('Value reflection policy is not feedback-only')
    base = ROOT / manifest['base_model']['path']
    memory_path = ROOT / manifest['provenance_memory']['path']
    base_sha = file_sha(base / 'model.safetensors')
    memory_sha = file_sha(memory_path)
    if base_sha != manifest['base_model']['weight_sha256']:
        raise ValueError('Base model digest mismatch')
    if memory_sha != manifest['provenance_memory']['sha256']:
        raise ValueError('Provenance memory digest mismatch')
    tokenizer = AutoTokenizer.from_pretrained(
        base,
        local_files_only=True,
        trust_remote_code=False,
    )
    with safe_open(
        str(base / 'model.safetensors'),
        framework='pt',
        device='cpu',
    ) as reader:
        embedding = reader.get_tensor('model.embed_tokens.weight')
    memory = ProvenanceMemory.load(memory_path, embedding, tokenizer)
    facts = []
    for fact in FACTS:
        text = memory.read(fact['id'])
        facts.append({
            'id': fact['id'],
            'exact': text == fact['text'],
        })
    if not all(fact['exact'] for fact in facts):
        raise ValueError('Provenance fact round-trip failed')
    positives = load_questions(
        ROOT / 'data/spora-provenance-curriculum-dev-v2-20261213.json'
    )
    reflective = load_questions(
        ROOT
        / 'data/spora-provenance-reflective-dev-v1-20261213.json'
    )
    negatives = load_questions(
        ROOT / 'data/backbone-free-comparison-20261213.json'
    )
    positive_hits = [
        question
        for question in positives
        if is_provenance_question(question)
    ]
    copy_hits = [
        question
        for question in positives
        if provenance_response_intent(question) == 'copy'
    ]
    expand_hits = [
        question
        for question in positives
        if provenance_response_intent(question) == 'expand'
    ]
    reflective_hits = [
        question
        for question in reflective
        if provenance_response_intent(question) == 'expand'
    ]
    negative_hits = [
        question
        for question in negatives
        if is_provenance_question(question)
    ]
    result = {
        'format': 'spora-free-chat-runtime-verification-v1',
        'manifest': str(args.manifest),
        'base_sha256': base_sha,
        'memory_sha256': memory_sha,
        'source_sha256': memory.source_sha256(),
        'facts_exact': sum(fact['exact'] for fact in facts),
        'facts': facts,
        'positive_questions': len(positives),
        'positive_route_hits': len(positive_hits),
        'positive_copy_intent': len(copy_hits),
        'positive_expand_intent': len(expand_hits),
        'reflective_questions': len(reflective),
        'reflective_route_hits': len(reflective_hits),
        'negative_questions': len(negatives),
        'negative_route_hits': len(negative_hits),
        'default_modes': manifest['runtime'],
    }
    if (
        len(positive_hits) != len(positives)
        or len(copy_hits) + len(expand_hits) != len(positives)
        or len(reflective_hits) != len(reflective)
        or negative_hits
    ):
        raise ValueError('Provenance route assertions failed')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'facts_exact': result['facts_exact'],
        'positive_route_hits': result['positive_route_hits'],
        'positive_questions': result['positive_questions'],
        'positive_copy_intent': result['positive_copy_intent'],
        'positive_expand_intent': result['positive_expand_intent'],
        'reflective_route_hits': result['reflective_route_hits'],
        'reflective_questions': result['reflective_questions'],
        'negative_route_hits': result['negative_route_hits'],
        'negative_questions': result['negative_questions'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'runs/research/spora-free-chat-runtime-verify-v1.json',
    )
    verify(parser.parse_args())
