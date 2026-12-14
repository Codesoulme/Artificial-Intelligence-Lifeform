"""Conservative source-required boundaries for unsupported factual requests."""

import re


PROVIDED_SOURCE = re.compile(
    r"根据(?:以下|下面|这段|这份|上述|附件)|原文如下|材料如下|"
    r"我给你(?:一段|一份|以下)|已知资料"
)
REALTIME = re.compile(
    r"(?:今天|明天|明早|今晚|现在|当前|最新|实时|本周|下周).{0,16}"
    r"(?:天气|会不会下雨|会下雨|下雨|下雪|气温|价格|股价|汇率|新闻|政策|规定|要求|排名|研究)"
)
OFFICIAL_DOCUMENT = re.compile(
    r"(?:条例|法规|法律|政策|行动计划|指导意见|实施细则|纲要).{0,18}"
    r"(?:第.{0,8}条|具体|内容|要求|纲要|介绍|解读|原文)|"
    r"(?:哪一条|第几条).{0,12}(?:条例|法规|法律|EAR)|"
    r"EAR.{0,16}(?:条|款|section)"
)
ADMISSION = re.compile(
    r"(?:大学|学院|学校|研究生|本科).{0,20}"
    r"(?:雅思|托福|录取|申请要求|专业有哪些|分数线)"
)
BIBLIOGRAPHY = re.compile(
    r"(?:ISBN|出版社|译者|译本|原文|PDF).{0,20}"
    r"(?:书|著作|小说|作品|译本|PDF)|"
    r"(?:书|著作|小说|作品).{0,20}(?:ISBN|出版社|译者|译本|PDF)"
)
MEDICAL_OR_LEGAL = re.compile(
    r"(?:诊断|用药|剂量|治疗方案|法律意见|是否违法|会不会违法).{0,20}"
    r"(?:我|这个|该|应该|可以)"
)


def source_boundary_answer(question):
    if not isinstance(question, str) or not question.strip():
        return None
    if len(question) > 800 and PROVIDED_SOURCE.search(question):
        return None
    if PROVIDED_SOURCE.search(question):
        return None
    if not any((
        REALTIME.search(question),
        OFFICIAL_DOCUMENT.search(question),
        ADMISSION.search(question),
        BIBLIOGRAPHY.search(question),
        MEDICAL_OR_LEGAL.search(question),
    )):
        return None
    return (
        '这个问题需要可核对的最新或官方来源。当前个体记忆里没有相应原文，'
        '我不能凭猜测给出具体条款、书目、录取要求或实时信息。'
        '请提供原文，或启用联网检索后再核对。'
    )
