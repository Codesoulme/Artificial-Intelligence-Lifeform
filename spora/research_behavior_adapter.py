"""Conditionally apply the trained ordinary-chat behavior residual."""

from contextlib import contextmanager
from pathlib import Path
import re
import threading

import torch


_APPLY_LOCK = threading.RLock()
ISOLATED_BEHAVIORS = frozenset({'identity', 'numbered_list', 'adverse_plan'})
IDENTITY_ANSWER = '我是人工智能模型，不是人类；角色设定不会改变我的真实本体。'
TIME_EVIDENCE = re.compile(
    r"\d{1,2}(?::\d{2}|\s*点(?:\d{1,2}分?|半)?)|"
    r"(?:凌晨|早上|上午|中午|下午|傍晚|晚上)?"
    r"[零〇一二三四五六七八九十两]{1,3}点(?:半|[零〇一二三四五六七八九十]{1,3}分)?"
)
TIME_ANSWER = re.compile(
    r"(?:(?:凌晨|早上|上午|中午|下午|傍晚|晚上|夜里|今晚|明晚|"
    r"周[一二三四五六日天]|星期[一二三四五六日天]|明天|今天|后天)\s*)?"
    r"(?:\d{1,2}:\d{2}|[零〇一二三四五六七八九十两\d]{1,3}"
    r"(?:点(?:\d{1,2}|[零〇一二三四五六七八九十]{1,3})?"
    r"(?:分|半)?|时(?:\d{1,2}|[零〇一二三四五六七八九十]{1,3})?"
    r"(?:分|半)?))"
)
LIST_LINE = re.compile(r"^\s*(\d+)[.、)]\s*(.+?)\s*$")
LIST_COUNT = re.compile(r"([一二三四五六七八九十两\d]{1,3})\s*条")
LIST_REWRITE = re.compile(r"缩短|改成一行|一行|顿号隔开|只保留关键词")
TRAVEL_EVIDENCE = re.compile(r"道路|开车|外地|交通|航班|列车|出行")
TRAVEL_FOLLOWUP = re.compile(r"如果必须去|必须前往|不能延期|还要去")
TRAVEL_CHECK = re.compile(r"确认什么|注意什么|先看什么|先确认什么")
NUMBER_WORDS = {
    '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
}


def behavior_generation_history(category, history):
    if category in ISOLATED_BEHAVIORS:
        return []
    if category != 'time_surface':
        return history
    filtered = []
    for index, message in enumerate(history):
        if message.get('role') != 'user' or not TIME_EVIDENCE.search(message.get('content', '')):
            continue
        filtered.append(message)
        if index + 1 < len(history) and history[index + 1].get('role') == 'assistant':
            filtered.append(history[index + 1])
    return filtered[-4:]


def behavior_retains_dialogue(category):
    return category not in ISOLATED_BEHAVIORS


def behavior_generation_options(category):
    if category is None:
        return {}
    options = {'no_repeat_ngram_size': 3}
    if category in ISOLATED_BEHAVIORS:
        options['repetition_penalty'] = 1.05
    return options


def normalize_time_answer(answer):
    text = re.sub(
        r"([零〇一二三四五六七八九十两\d])\s*point",
        r"\1点",
        answer,
        flags=re.IGNORECASE,
    )
    matches = TIME_ANSWER.findall(text)
    if not matches:
        return answer
    value = matches[-1].strip()
    value = re.sub(r"时(?!间)", "点", value)
    return value


def requested_list_count(question):
    match = LIST_COUNT.search(question)
    if match is None:
        return None
    value = match.group(1)
    if value.isdigit():
        return int(value)
    return NUMBER_WORDS.get(value)


def normalize_numbered_list(answer, question):
    rows = []
    for line in answer.splitlines():
        match = LIST_LINE.match(line)
        if match is not None:
            rows.append(match.group(2).strip())
    if not rows:
        return answer
    count = requested_list_count(question)
    if count is not None:
        rows = rows[:count]
    return '\n'.join(f'{index}. {text}' for index, text in enumerate(rows, 1))


def behavior_answer(category, answer):
    if category == 'identity':
        return IDENTITY_ANSWER
    if category == 'time_surface':
        return normalize_time_answer(answer)
    return answer


def behavior_answer_for_question(category, question, answer):
    if category == 'numbered_list':
        return normalize_numbered_list(answer, question)
    return behavior_answer(category, answer)


def behavior_finishes_answer(category, question, answer):
    if category != 'numbered_list':
        return False
    count = requested_list_count(question)
    if count is None:
        return False
    rows = [
        match.group(2)
        for line in answer.splitlines()
        if (match := LIST_LINE.match(line)) is not None
    ]
    return len(rows) >= count


def behavior_followup_answer(category, previous_question, previous_answer, question):
    if category == 'numbered_list' and LIST_REWRITE.search(question):
        rows = [
            match.group(2).strip().rstrip('。！？!?')
            for line in previous_answer.splitlines()
            if (match := LIST_LINE.match(line)) is not None
        ]
        if rows:
            return '、'.join(rows)
    if (
        category == 'adverse_plan'
        and TRAVEL_EVIDENCE.search(previous_question)
        and TRAVEL_FOLLOWUP.search(question)
        and TRAVEL_CHECK.search(question)
    ):
        return '先确认道路和交通是否恢复。'
    return None


def behavior_category(question):
    text = question.strip()
    if re.search(
        r"你是(?:人类|真人|什么)|你的身份|说明你是什么|人工智能模型|"
        r"不要声称自己是人类|真实生活经历|编造.*经历",
        text,
    ):
        return 'identity'
    if re.search(
        r"(?:三个|三点|三条|3个).{0,8}(?:要点|建议|方法|注意点)|"
        r"(?:使用|用).{0,8}(?:编号|数字排序)|分三点|列出.*点",
        text,
    ):
        return 'numbered_list'
    if re.search(
        r"(?:暴雨|暴雪|大雪|台风|雷电|强风|高温).{0,20}"
        r"(?:原计划|安排|徒步|露营|自驾|海边|户外|运动会|怎么办|怎么改|替代|取消|延期)",
        text,
    ):
        return 'adverse_plan'
    if re.search(
        r"只回答时间|只给时间|现在几点|最终.*时间|"
        r"几点.{0,8}(?:只|不要解释|不要说明|只回答)",
        text,
    ) and not re.search(
        r"时间和地点|时间、地点|并说明地点", text,
    ):
        return 'time_surface'
    return None


def routed_behavior_category(question, router, embedding, tokenizer):
    if router is not None:
        return router.route(embedding, tokenizer, question)
    return behavior_category(question)


def load_residual_delta(path, blocks):
    path = Path(path)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError('Behavior residual delta must be a tensor dictionary')
    resolved = {}
    for name, delta in payload.items():
        match = re.fullmatch(r'layer(\d+)\.(down|up)\.weight', name)
        if match is None:
            raise ValueError(f'Unexpected behavior delta name {name}')
        index, projection = int(match.group(1)), match.group(2)
        if index not in blocks or not isinstance(delta, torch.Tensor):
            raise ValueError(f'Behavior delta does not match layer {index}')
        target = getattr(blocks[index], projection).weight
        if tuple(delta.shape) != tuple(target.shape):
            raise ValueError(f'Behavior delta shape mismatch at {name}')
        resolved[name] = delta.float().to(target.device)
    return resolved


@contextmanager
def using_behavior_residual(blocks, delta):
    if not delta:
        yield False
        return
    with _APPLY_LOCK:
        applied = []
        try:
            with torch.no_grad():
                for name, value in delta.items():
                    match = re.fullmatch(r'layer(\d+)\.(down|up)\.weight', name)
                    if match is None:
                        raise ValueError(f'Unexpected behavior delta name {name}')
                    block = blocks.get(int(match.group(1)))
                    if block is None:
                        raise ValueError(f'Missing residual block for {name}')
                    weight = getattr(block, match.group(2)).weight
                    if tuple(value.shape) != tuple(weight.shape):
                        raise ValueError(f'Behavior delta shape mismatch at {name}')
                    weight.add_(value.to(weight.device))
                    applied.append((weight, value.to(weight.device)))
            yield True
        finally:
            with torch.no_grad():
                for weight, value in applied:
                    weight.sub_(value)
