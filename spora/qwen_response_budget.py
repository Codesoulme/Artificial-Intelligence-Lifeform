"""Question-aware generation limits and safe staged continuation."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from spora.conversation_metrics import repetition_metrics


LONG_REQUEST = re.compile(
    r"完整|详细|长篇|长文|论文|报告|方案|不少于|至少\s*\d+\s*字|"
    r"\d+\s*字左右|分点展开|逐步说明|写一篇|写一段|写一份|"
    r"写一下|撰写|起草|论述|研究展望|listing|essay|report",
)
MEDIUM_REQUEST = re.compile(
    r"解释|分析|比较|计划|步骤|建议|总结|改写|扩写|续写"
)
LONG_FOLLOWUP = re.compile(
    r"继续|接着|整合|增加|扩写|丰富|展开|补充|完善|"
    r"各段|字数|再写|详细点"
)
EXPLICIT_CHARACTERS = re.compile(r"(?<![\d.])(\d{2,5})\s*字")
HEADING_LINE = re.compile(
    r'^\s{0,3}(?:#{1,6}\s+(.+)|'
    r'(?:[0-9]+|[一二三四五六七八九十]+)[.、)]\s*(.+))\s*$'
)
HEADING_NUMBER = re.compile(
    r'^(?:[0-9]+|[一二三四五六七八九十]+)[.、)]?\s*'
)
MAX_HEADING_CHARACTERS = 60
CONTINUE_REQUEST = re.compile(
    r"^(?:继续|接着写|继续回答|接着说)[。！？!?]*$"
)
CONTINUATION_INSTRUCTION = (
    '接着上一条未完成回答继续写。直接输出后续内容，'
    '不要重复已经写过的句子，完成时正常结束。'
)
STAGED_NOTICE = '\n\n内容较长，本段已到长度上限。回复“继续”可接着写。'
TARGET_NOTICE = '\n\n目标篇幅尚未达到。回复“继续”可接着写。'
RETRY_FAILED_NOTICE = '未能生成达到目标篇幅的扩写。'
RETRY_INSTRUCTION = (
    '不要询问用户，不要回复“明白”“好的”“请继续”或要求用户重复需求。'
    '不得重复已有标题、编号和项目。'
    '直接基于已有对话写出完整正文，完成当前扩写、整合或修改任务。'
)
META_REPLY_MARKERS = (
    '明白了',
    '明白',
    '请继续',
    '提出您的需求',
    '提出您的需要',
    '提供更多信息',
    '提供更多内容',
    '告诉我',
    '需要您',
)
AUTO_CONTINUATION_TOTAL = 768
LONG_CONTINUATION_TOTAL = 1024
MAX_TOTAL_GENERATION = 2048
EXPLICIT_LENGTH_MARGIN = 256
LONG_TARGET_CHARACTERS = 600
TARGET_LENGTH_TOLERANCE = .8
MIN_CONTINUATION_BUDGET = 64
SEGMENT_REPETITION_MIN_CHARS = 80
SEGMENT_REPETITION_UNIT_MIN_CHARS = 16
SEGMENT_REPETITION_THRESHOLD = .90


@dataclass(frozen=True)
class GenerationPlan:
    initial_tokens: int
    total_tokens: int
    requested_characters: int | None
    target_characters: int | None
    expected_segments: int


def generation_budget(question, default=256):
    if type(default) is not int or not 1 <= default <= 2_048:
        raise ValueError('Default generation budget is invalid')
    if not isinstance(question, str):
        return default
    if LONG_REQUEST.search(question):
        return max(default, 512)
    if MEDIUM_REQUEST.search(question):
        return max(default, 320)
    return default


def requested_characters(question):
    if not isinstance(question, str):
        return None
    matches = [
        int(match.group(1))
        for match in EXPLICIT_CHARACTERS.finditer(question)
    ]
    matches = [value for value in matches if 100 <= value <= 20_000]
    return max(matches) if matches else None


def generation_plan(question, default=256, history=None):
    explicit = requested_characters(question)
    initial = generation_budget(question, default)
    if explicit is not None and explicit >= 500:
        initial = max(initial, 512)
    long_context = bool(
        isinstance(history, list)
        and any(
            isinstance(message, dict)
            and message.get('role') == 'assistant'
            and isinstance(message.get('content'), str)
            and len(message['content']) >= 800
            for message in history[-4:]
        )
    )
    followup = bool(
        isinstance(question, str)
        and LONG_FOLLOWUP.search(question)
    )
    long_request = bool(
        isinstance(question, str)
        and LONG_REQUEST.search(question)
    )
    long_mode = bool(explicit is not None or long_request or (
        long_context and followup
    ))
    if explicit is not None:
        total = max(
            AUTO_CONTINUATION_TOTAL,
            explicit + EXPLICIT_LENGTH_MARGIN,
        )
        total = min(MAX_TOTAL_GENERATION, total)
    elif long_mode:
        total = LONG_CONTINUATION_TOTAL
    else:
        total = AUTO_CONTINUATION_TOTAL
    total = max(total, initial)
    expected_segments = (total + initial - 1) // initial
    return GenerationPlan(
        initial_tokens=initial,
        total_tokens=total,
        requested_characters=explicit,
        target_characters=(
            explicit if explicit is not None
            else LONG_TARGET_CHARACTERS if long_mode
            else None
        ),
        expected_segments=expected_segments,
    )


def continuation_budget(initial, generated, total=AUTO_CONTINUATION_TOTAL):
    if type(initial) is not int or not 1 <= initial <= 2_048:
        raise ValueError('Initial generation budget is invalid')
    if type(generated) is not int or generated < 0:
        raise ValueError('Generated token count is invalid')
    if type(total) is not int or total < initial:
        raise ValueError('Total generation budget is invalid')
    remaining = total - generated
    if remaining < MIN_CONTINUATION_BUDGET:
        return 0
    return min(initial, remaining)


def visible_character_count(answer):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    return sum(not character.isspace() for character in answer)


def length_target_reached(
    answer,
    target,
    tolerance=TARGET_LENGTH_TOLERANCE,
):
    if target is None:
        return True
    if type(target) is not int or target < 1:
        raise ValueError('Target length is invalid')
    if not isinstance(tolerance, (int, float)) or not 0 < tolerance <= 1:
        raise ValueError('Target tolerance is invalid')
    required = max(1, int(target * tolerance))
    return visible_character_count(answer) >= required


def is_meta_only_answer(answer, maximum=220):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    if type(maximum) is not int or maximum < 1:
        raise ValueError('Meta reply maximum is invalid')
    compact = re.sub(r'\s+', '', answer)
    if not compact or len(compact) > maximum:
        return False
    markers = sum(
        compact.count(marker)
        for marker in META_REPLY_MARKERS
    )
    return markers >= 2 or (len(compact) <= 80 and markers >= 1)


def direct_retry_prompt(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Retry question is invalid')
    return question.strip() + '\n' + RETRY_INSTRUCTION


def heading_titles(answer):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    titles = []
    for line in answer.splitlines():
        match = HEADING_LINE.match(line)
        if match is None:
            continue
        title = (match.group(1) or match.group(2) or '').strip()
        title = title.strip('*# ')
        if title and len(title) <= MAX_HEADING_CHARACTERS:
            titles.append(title)
    return titles


def normalize_heading(title):
    if not isinstance(title, str):
        raise ValueError('Heading must be text')
    title = HEADING_NUMBER.sub('', title.strip())
    title = re.sub(r'[^\w\u4e00-\u9fff]+', '', title)
    return title.casefold()


def duplicate_heading_pairs(answer, threshold=.78):
    if not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
        raise ValueError('Heading similarity threshold is invalid')
    normalized = [
        normalize_heading(title)
        for title in heading_titles(answer)
    ]
    normalized = [title for title in normalized if len(title) >= 4]
    duplicates = []
    for index, left in enumerate(normalized):
        for right in normalized[index + 1:]:
            if left == right or left in right or right in left:
                duplicates.append((left, right))
                continue
            if SequenceMatcher(None, left, right).ratio() >= threshold:
                duplicates.append((left, right))
    return duplicates


def deduplicate_headings(answer, threshold=.78):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    kept = []
    normalized = []
    changed = False
    for line in answer.splitlines():
        match = HEADING_LINE.match(line)
        if match is None:
            kept.append(line)
            continue
        title = (match.group(1) or match.group(2) or '').strip()
        title = title.strip('*# ')
        key = normalize_heading(title)
        duplicate = bool(
            title
            and len(title) <= MAX_HEADING_CHARACTERS
            and len(key) >= 4
            and any(
                key == previous
                or key in previous
                or previous in key
                or SequenceMatcher(None, key, previous).ratio() >= threshold
                for previous in normalized
            )
        )
        if duplicate:
            changed = True
            continue
        kept.append(line)
        if key and len(title) <= MAX_HEADING_CHARACTERS:
            normalized.append(key)
    if not changed:
        return answer
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(kept)).strip()


def _repetition_units(answer):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    body_lines = []
    for line in answer.splitlines():
        if HEADING_LINE.match(line):
            continue
        body_lines.append(line)
    body = '\n'.join(body_lines)
    units = []
    for unit in re.split(r'[。！？!?；;\n]+', body):
        normalized = re.sub(r'\s+', '', unit)
        normalized = re.sub(r'[^\w\u4e00-\u9fff]+', '', normalized)
        if len(normalized) >= SEGMENT_REPETITION_UNIT_MIN_CHARS:
            units.append(normalized.casefold())
    return units


def segment_repetition_score(existing, addition, ngram_size=5):
    if not isinstance(ngram_size, int) or ngram_size < 2:
        raise ValueError('N-gram size is invalid')
    candidate_units = _repetition_units(addition)
    existing_units = _repetition_units(existing)
    candidate_text = ''.join(candidate_units)
    existing_text = ''.join(existing_units)
    if not candidate_text or not existing_text:
        return 0.0
    candidate_ngrams = {
        candidate_text[index:index + ngram_size]
        for index in range(len(candidate_text) - ngram_size + 1)
    }
    existing_ngrams = {
        existing_text[index:index + ngram_size]
        for index in range(len(existing_text) - ngram_size + 1)
    }
    if not candidate_ngrams:
        return 0.0
    ngram_score = (
        len(candidate_ngrams & existing_ngrams)
        / len(candidate_ngrams)
    )
    unit_scores = []
    for candidate in candidate_units:
        if candidate in existing_text:
            unit_scores.append(1.0)
            continue
        unit_scores.append(max(
            (
                SequenceMatcher(None, candidate, previous).ratio()
                for previous in existing_units
            ),
            default=0.0,
        ))
    unit_score = max(unit_scores, default=0.0)
    return max(ngram_score, unit_score)


def continuation_is_repetitive(existing, addition):
    if visible_character_count(addition) < SEGMENT_REPETITION_MIN_CHARS:
        return False
    candidate = repetition_metrics(addition)
    if (
        candidate['obvious_loop']
        or candidate['repeated_4gram_fraction'] >= .6
    ):
        return True
    if (
        segment_repetition_score(existing, addition)
        >= SEGMENT_REPETITION_THRESHOLD
    ):
        return True
    before = repetition_metrics(existing)
    merged = merge_continuation(existing, addition)
    after = repetition_metrics(merged)
    return bool(
        (after['obvious_loop'] and not before['obvious_loop'])
        or (
            after['repeated_4gram_fraction'] >= .6
            and after['repeated_4gram_fraction']
            >= before['repeated_4gram_fraction'] + .05
        )
    )


def continuation_guidance(existing, target=None):
    if not isinstance(existing, str):
        raise ValueError('Existing answer must be text')
    current = visible_character_count(existing)
    guidance = (
        f'当前回答约 {current} 个非空白字符。'
        '只补充尚未完成的内容，不重复已经写过的句子。'
    )
    if target is not None:
        guidance += f'目标是至少 {target} 字，达到目标后正常结束。'
    titles = heading_titles(existing)
    if titles:
        recent = '；'.join(titles[-8:])
        guidance += (
            f'已经使用的章节标题：{recent}。'
            '续写只能新增不同章节；不得重复、改写或同义复述已有标题。'
        )
    if duplicate_heading_pairs(existing):
        guidance += '已有正文出现相似标题，后续不得再写这些主题。'
    return guidance


def trim_incomplete(answer):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    boundaries = [
        match.end()
        for match in re.finditer(r'[。！？!?；;\n]', answer)
    ]
    if not boundaries:
        return answer.rstrip()
    end = boundaries[-1]
    if end < len(answer) * .5:
        return answer.rstrip()
    return answer[:end].rstrip()


def merge_continuation(existing, addition):
    if not isinstance(existing, str) or not isinstance(addition, str):
        raise ValueError('Continuation text must be strings')
    addition = addition.lstrip()
    maximum = min(len(existing), len(addition), 400)
    overlap = 0
    for size in range(maximum, 0, -1):
        if existing[-size:] == addition[:size]:
            overlap = size
            break
    remainder = addition[overlap:].lstrip()
    if not remainder:
        return existing.strip()
    separator = '\n\n' if existing.strip() else ''
    return (existing.rstrip() + separator + remainder).strip()
