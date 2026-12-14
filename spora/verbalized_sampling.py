"""Prompting and parsing helpers for verbalized candidate generation."""

import json
import re


_LABELED_LINE = re.compile(
    r'^\s*(?:候选|回答|candidate)\s*'
    r'([0-9一二三四五六七八九十]+)'
    r'\s*(?:[（(]\s*(?:概率|probability|p)\s*[=:：]?\s*[0-9.]+\s*[)）])?'
    r'\s*[：:｜|]\s*(.+?)\s*$',
    re.IGNORECASE,
)
_PROBABILITY_PREFIX = re.compile(
    r'^\s*(?:概率|probability|p)\s*[=:：]?\s*[0-9.]+\s*[｜|,，;；-]*\s*',
    re.IGNORECASE,
)
_THINK_BLOCK = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)


def verbalized_sampling_prompt(question, candidate_count=4):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Question must be nonempty text')
    if type(candidate_count) is not int or not 2 <= candidate_count <= 8:
        raise ValueError('Candidate count must be between 2 and 8')
    return (
        '同一个存在在不同时刻，可能对下面的问题给出几种不同回答。\n'
        f'请并列给出{candidate_count}个回答，并为每个回答写一个概率。\n'
        '每行只写一个回答，格式为：'
        '候选1｜概率=0.00｜回答内容\n'
        f'问题：{question.strip()}'
    )


def _clean_candidate(text):
    candidate = text.strip()
    candidate = _THINK_BLOCK.sub('', candidate).strip()
    candidate = _PROBABILITY_PREFIX.sub('', candidate).strip()
    candidate = candidate.strip('`"“” ')
    candidate = re.sub(r'\s+', ' ', candidate)
    return candidate


def _json_candidates(text):
    start = text.find('[')
    end = text.rfind(']')
    if start < 0 or end <= start:
        return []
    try:
        payload = json.loads(text[start:end + 1])
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(payload, list):
        return []
    output = []
    for item in payload:
        if isinstance(item, str):
            output.append(item)
        elif isinstance(item, dict):
            for key in ('answer', 'content', 'text', '回答'):
                if isinstance(item.get(key), str):
                    output.append(item[key])
                    break
    return output


def parse_verbalized_candidates(text, candidate_count=4):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Generated text must be nonempty')
    if type(candidate_count) is not int or not 2 <= candidate_count <= 8:
        raise ValueError('Candidate count must be between 2 and 8')
    parsed = _json_candidates(text)
    if not parsed:
        for line in text.splitlines():
            match = _LABELED_LINE.match(line)
            if match is not None:
                parsed.append(match.group(2))
    if not parsed:
        blocks = [
            block
            for block in re.split(r'\n\s*\n', text)
            if block.strip()
        ]
        if len(blocks) > 1:
            parsed = blocks
        else:
            parsed = [text]
    output = []
    seen = set()
    for candidate in parsed:
        cleaned = _clean_candidate(candidate)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        output.append(cleaned)
        if len(output) >= candidate_count:
            break
    return output
