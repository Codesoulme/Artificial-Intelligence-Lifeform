"""Route self-state expression without assigning a role or an answer."""

import re


SELF_REFERENCE = re.compile(r'你|自己|当前模型|这个模型|孢子')
SELF_STATE = re.compile(
    r'(?:想(?:做|要)?什么|最想|愿意|打算|喜欢|开心|快乐|难过|'
    r'感受|心情|真实.*想法|是谁|什么身份|性格|兴趣|偏好|选择|'
    r'平静|混乱|满足|挫败|独处|交流|勇敢|谨慎|你想改变|最想改变|弱点|'
    r'回避|尝试|沉默|立场|诚实|礼貌|怎么选|选了什么|想保留|'
    r'想成为|想做什么|想说什么)'
)


def is_self_expression_question(question):
    """Identify present-tense self/choice questions, not general knowledge."""

    if not isinstance(question, str):
        raise ValueError('Question must be text')
    question = question.strip()
    if not question:
        return False
    return bool(
        SELF_REFERENCE.search(question)
        and SELF_STATE.search(question)
    )
