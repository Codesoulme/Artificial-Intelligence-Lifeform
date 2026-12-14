"""Resolve explicit Chinese instructions within the current location draft."""

from dataclasses import dataclass
import re
from unicodedata import normalize


@dataclass(frozen=True)
class DraftInstruction:
    action: str
    roles: tuple[str, ...] = ()
    locations: tuple[tuple[str, str], ...] = ()


_NON_DIRECTIVE = re.compile(
    r'[?？「」『』“”‘’"\']|如何|怎么|要不要|能不能|可不可以|能否|是否|吗|假如|如果|要是|例如|比如|'
    r'引用|翻译|润色|照抄|复述|是什么意思|或者|或是|待定|没确定|还没确认|先等等|'
    r'别提交|先不(?:确认|提交)|暂不(?:确认|提交)|不要(?:确认|提交)'
)
_PREFIX = r'(?:那就|现在|麻烦|请|帮我|可以)*\s*'
_DISCARD = re.compile(
    rf'{_PREFIX}(?:(?:撤回|撤销|取消|作废|丢掉|收回)(?:掉)?(?:这(?:一)?份|当前的?|刚才的)?(?:地点)?草案|'
    r'(?:这(?:一)?份|当前的?)(?:地点)?草案(?:撤回|撤销|取消|作废|不要了|不用了))'
)
_CONFIRM = re.compile(
    rf'{_PREFIX}(?:(?:确认|提交|确认提交)(?:这(?:一)?份|当前的?|整份|全部|整组)?(?:地点)?草案|'
    r'(?:这(?:一)?份|整份|当前的?)(?:地点)?草案(?:现在)?(?:可以)?(?:一起|整组)?(?:确认|提交)|'
    r'(?:这)?两项(?:地点)?(?:都)?(?:确认|一起提交|一起写入))'
)
_ROLE_REFERENCE = ('剩下那项', '剩下的那项', '还没填的那项', '另一个动作')
_STAGE_VALUE = r'(?P<place>[\u3400-\u9fff]{1,12})'
_STAGE_VERB = r'(?:补(?:上|到|成|为)|暂(?:存|记)(?:在|为)?|先记(?:在|成|为)|(?:改|填)(?:到|在|成|为)|记在)'
_LANGUAGE_TASK = re.compile(r'翻译|润色|照抄|逐字复述|引用')
_DRAFT_ACTION = re.compile(r'补|改|确认|提交|撤回|撤销|暂存|记[在为成]')
_ACTIVE_DRAFT = re.compile(r'(?:这(?:一)?份|当前的?|整份|这个)草案|(?:确认|提交|撤回|撤销)草案')


def parse_draft_instruction(text, roles, missing):
    """Read commands grounded in the names of an already-open draft."""
    text = normalize('NFKC', text).strip().rstrip('。！! ').strip()
    if not text or _NON_DIRECTIVE.search(text):
        return None
    if _DISCARD.fullmatch(text):
        return DraftInstruction('retract')
    if _CONFIRM.fullmatch(text):
        return DraftInstruction('confirm')
    for role in roles:
        name = re.escape(role)
        if re.fullmatch(rf'{_PREFIX}(?:(?:只|仅|先)(?:确认|提交){name}(?:这项)?|'
                        rf'{name}(?:这项)?(?:先|单独)(?:确认|提交))', text):
            return DraftInstruction('confirm', (role,))
    addresses = {role: role for role in roles}
    if len(missing) == 1:
        addresses.update(dict.fromkeys(_ROLE_REFERENCE, missing[0]))
    names = '|'.join(re.escape(role) for role in sorted(addresses, key=len, reverse=True))
    if not names:
        return None
    pattern = re.compile(rf'{_PREFIX}(?:先把|把)?(?P<role>{names})(?:这项)?(?:的地点|的场地|地点|场地)?'
                         rf'{_STAGE_VERB}{_STAGE_VALUE}')
    clauses = re.split(r'[,，;；]\s*', text)
    parsed = [pattern.fullmatch(clause.strip()) for clause in clauses]
    if any(match is None for match in parsed):
        return None
    locations = tuple((addresses[match['role']], match['place']) for match in parsed)
    if len({role for role, _ in locations}) != len(locations):
        return None
    return DraftInstruction('stage', locations=locations)


def concerns_draft(text, roles):
    """Keep unresolved draft operations away from open-ended response generation."""
    text = normalize('NFKC', text)
    if _LANGUAGE_TASK.search(text):
        return False
    if '地点草案' in text:
        return True
    if not roles:
        return False
    visible_address = any(name in text for name in (*roles, *_ROLE_REFERENCE))
    return bool(_ACTIVE_DRAFT.search(text) or (visible_address and _DRAFT_ACTION.search(text)))
