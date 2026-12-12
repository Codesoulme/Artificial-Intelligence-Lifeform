"""Question-aware generation limits and safe staged continuation."""

import re


LONG_REQUEST = re.compile(
    r"完整|详细|长篇|长文|论文|报告|方案|不少于|至少\s*\d+\s*字|"
    r"\d+\s*字左右|分点展开|逐步说明"
)
MEDIUM_REQUEST = re.compile(
    r"解释|分析|比较|计划|步骤|建议|总结|改写|扩写|续写"
)
CONTINUE_REQUEST = re.compile(
    r"^(?:继续|接着写|继续回答|接着说)[。！？!?]*$"
)
CONTINUATION_INSTRUCTION = (
    '接着上一条未完成回答继续写。直接输出后续内容，'
    '不要重复已经写过的句子，完成时正常结束。'
)
STAGED_NOTICE = '\n\n内容较长，本段已到长度上限。回复“继续”可接着写。'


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
