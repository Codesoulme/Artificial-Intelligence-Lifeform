"""Select and apply a complete set of role writes for one dialogue turn."""

import re

import torch
from torch import nn
from torch.nn import functional as F


class RoleUpdateIntent(nn.Module):
    """Score no update, either role, and a paired update with shared role scoring."""

    def __init__(self, hidden, width=48):
        super().__init__()
        self.turn = nn.Linear(hidden * 2, width)
        self.role = nn.Linear(hidden, width, bias=False)
        self.candidate = nn.Linear(width, 1)
        self.count = nn.Linear(width, 3)

    def forward(self, turn, roles, present):
        common = self.turn(turn)
        local = self.role(roles)
        counts = self.count(F.gelu(common + local.mean(dim=1)))
        a, b = self.candidate(F.gelu(common[:, None] + local)).squeeze(-1).unbind(dim=1)
        p, q = present.unbind(dim=1)
        return torch.stack((counts[:, 0],
                            (counts[:, 1] + a).masked_fill(~p, -torch.inf),
                            (counts[:, 1] + b).masked_fill(~q, -torch.inf),
                            (counts[:, 2] + a + b).masked_fill(~(p & q), -torch.inf)), dim=1)


WAIT_FOR_BOTH = 4


class RoleWritePolicy(RoleUpdateIntent):
    """Distinguish an incomplete batch from an ordinary no-write turn."""

    def __init__(self, hidden, width=48):
        super().__init__(hidden, width)
        self.wait = nn.Sequential(nn.Linear(hidden * 2, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, turn, roles, present):
        existing = super().forward(turn, roles, present)
        wait = self.wait(turn).masked_fill(~present.all(dim=1, keepdim=True), -torch.inf)
        return torch.cat((existing, wait), dim=1)


def authorized_roles(roles, choice):
    """Turn the supported write choices into an ordered batch, including explicit wait."""
    if type(choice) is not int or not 0 <= choice <= WAIT_FOR_BOTH:
        raise ValueError('Unknown role write decision')
    return tuple(role for index, role in enumerate(roles) if choice & (1 << index))


_BATCH = r'(?:两(?:项|处|条|个)|双项|全部|所有|整组|同(?:一)?批|一起|另一(?:项|处|条))'
_SUBMIT = r'(?:写(?:入|进去|下)?|记录|记(?:下|进去)?|录入|登记|入档|落笔|提交|处理)'
_WAIT_CONDITION = re.compile(
    rf'(?<!不用)(?<!不必)(?<!无须)(?<!不要)(?<!需要)(?:等(?:到)?|待){_BATCH}[^。！？]{{0,28}}?(?:后|才|再)[^。！？]{{0,10}}?{_SUBMIT}'
    rf'|(?:缺(?:少|了)?(?:第二|另一|任意一)(?:处|项|条)|(?:任何|任意)一(?:项|处)未齐)'
    rf'[^。！？]{{0,20}}?(?:保持(?:原|现有)|不要{_SUBMIT}|不(?:能|要)?{_SUBMIT})'
    rf'|(?:先(?:都|一律)(?:搁着|等着|别动)|{_BATCH}[^。！？]{{0,10}}?先别{_SUBMIT})'
    rf'[^。！？]{{0,25}}?(?:没[^。！？]{{0,8}}?前不{_SUBMIT}|齐(?:了|备)?再{_SUBMIT})'
    rf'|{_BATCH}[^。！？]{{0,10}}?(?:齐了|齐备|填全|补全|凑齐)(?:后|才|再)[^。！？]{{0,10}}?{_SUBMIT}'
)
_NOT_CURRENT_DIRECTIVE = re.compile(r'引用|翻译|润色|示例|照抄|句子的意思|[“”「」『』]')
_ALLOW_OVERRIDE = re.compile(rf'(?:允许|可(?:以)?|不用等|不必等)[^。！？]{{0,14}}?先{_SUBMIT}')


def batch_wait_directive(text):
    """Recognize explicit batch conditions without guessing the single-role exception."""
    return bool(_WAIT_CONDITION.search(text) and not _NOT_CURRENT_DIRECTIVE.search(text) and not _ALLOW_OVERRIDE.search(text))


def complete_role_writes(required, proposed):
    """Select exactly the authorized roles and return an empty batch on incomplete evidence."""
    return {role: proposed[role] for role in required} if required and set(required) <= proposed.keys() else {}


_REVISION = re.compile(r'改|更换|换到|换成|挪|移到|移至|调整|变更|作废|停用|撤掉|新地(?:点|址)|敲定')


def rank_role_spans(options, turn, current, *, penalty):
    """Demote a known value when an approved turn indicates a revision."""
    if not (current and current in turn and penalty and _REVISION.search(turn)):
        return options
    return sorted(((value, margin - penalty if value == current else margin) for value, margin in options),
                  key=lambda span: span[1], reverse=True)
