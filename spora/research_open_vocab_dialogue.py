"""Connect bounded Chinese references to the paged open-vocabulary memory."""

from dataclasses import dataclass
import re
import unicodedata

import torch

from .research_version_timeline import VersionQuery, parse_version_query
from .research_version_clarification import classify_version_reply
from .revision_routing import parse_revision_reference


FIELDS = {'drink': r'饮品|饮料|喝的', 'work': r'岗位|职务|工作|职业', 'place': r'会合|碰面|地点|地名'}
_META = re.compile(r'翻译|改写|复述|造句|解释(?:句子|说法)|别查|不要查|不用查|暂不查|先不查|请勿查')
_ANCHOR = re.compile(r'最早|首版|初版|起初|目前|当前|现行|现在|此刻|当下|最新|上一版|上一份|前一版|第[0-9一二两三四五六七八九十零〇百千]+(?:个版本|份|版|次)')
_PREVIOUS = re.compile(r'(?:最后|最近)一次(?:更正|更新|变更|调整|修改)(?:发生)?(?:之前|以前|前)')
_SPOKEN = re.compile(r'上回|末次|刚登记|头一回|还保留|沿用|换掉|那时候')
_BOUNDARY = '，,。！!？?：:；;、 \t\n'
_NAME_ONLY = re.compile(r'只(?:写|报|说|答|给|要)(?:出|我)?(?:登记)?(?:名称|名字|品名|地名|岗位名)|答名称即可')
_LOOKUP = re.compile(r'登记|档案|记录|请查|想查|查阅|核对|查一下')
_RECENT_LOOKUP = re.compile(r'(?:换掉|换下|仍保留|还保留).{0,7}(?:什么|哪[个种一项款样])')
_CHOICES = (('现用版', VersionQuery('current')), ('最初登记版', VersionQuery('ordinal', 1)),
            ('现用前一版', VersionQuery('previous')))
_FRAME = {'drink': ('登记的饮品是', '饮品栏填的是', '记录里的饮品是'),
          'work': ('登记的工作岗位是', '所登记的岗位是', '记录里的职务是'),
          'place': ('登记的会合地点是', '记录里的会合地点是', '这份记录约在')}


def reply_context(field, question):
    index = tuple(FIELDS).index(field)
    return 2 * index + int(not _NAME_ONLY.search(question))


class ContextReply:
    """Bind one verified field and requested reply format to a whole-value head."""

    def __init__(self, head, context):
        self.head, self.context = head, context

    def choose(self, hidden, native_logits, *, copied, room_for_copy, memory_fraction):
        slot, token = self.head.choose_slot(hidden, native_logits, copied=int(copied), available=(room_for_copy,),
            memory_fraction=memory_fraction, field_ids=torch.tensor([self.context], device=hidden.device))
        return token if slot is None else None


class PhasedReply(ContextReply):
    """Decode a bounded factual sentence with a single intact memory span."""

    def __init__(self, head, context, field, tokenizer):
        super().__init__(head, context)
        self.prefixes = tuple(tuple(tokenizer.encode(text, add_special_tokens=False)) for text in _FRAME[field])
        self.ending = [*tokenizer.encode('。', add_special_tokens=False), tokenizer.eos_token_id]
        if not all(1 <= len(tokens) <= 8 for tokens in self.prefixes) or len(self.ending) > 3:
            raise ValueError('Reply frame does not fit the decoding budget')
        self.prefix = ()
        self.suffix_position = 0

    def choose(self, hidden, native_logits, *, copied, room_for_copy, memory_fraction):
        if copied:
            result = self.ending[self.suffix_position]
            self.suffix_position += 1
            return result
        if self.prefix in self.prefixes and room_for_copy:
            return None
        options = sorted({candidate[len(self.prefix)] for candidate in self.prefixes
                          if candidate[:len(self.prefix)] == self.prefix and len(candidate) > len(self.prefix)})
        if not options:
            raise ValueError('No admissible prefix continuation before the memory span')
        learned = self.head(hidden, torch.tensor(0, dtype=torch.long, device=hidden.device),
                            field_ids=torch.tensor([self.context], device=hidden.device))
        learned = learned.softmax(-1)[self.head.slots:] * memory_fraction
        probabilities = native_logits.float().softmax(-1) * (1 - memory_fraction)
        probabilities.scatter_add_(0, self.head.scaffold_tokens, learned)
        token = options[int(probabilities[options].argmax())]
        self.prefix = (*self.prefix, token)
        return token


@dataclass(frozen=True)
class PendingPageLookup:
    key: int
    question: str
    versions: tuple
    options: tuple

    @property
    def clarification(self):
        labels = [label for label, _ in self.options]
        return '这条记录有多个版本。你想查' + '、'.join(labels[:-1]) + '，还是' + labels[-1] + '？'


def pending_lookup(key, question, versions):
    if not versions or len(versions) < 2:
        return None
    explicit = [parse_version_query(clause) for clause in re.split(r'还是|或者|或是', question)]
    choices = tuple((label, query) for label, query in _CHOICES if query in explicit)
    if len(explicit) == 2 and len(choices) == 2:
        candidates = choices
    elif _LOOKUP.search(question) or _RECENT_LOOKUP.search(question):
        candidates = _CHOICES
    else:
        return None
    distinct = {}
    for label, req in candidates:
        found, event = resolve_event(req, versions)
        if found:
            distinct.setdefault(versions[-1] if event is None else event, (label, req))
    if len(distinct) < 2:
        return None
    return PendingPageLookup(key, question, tuple(versions), tuple(distinct.values()))


def resolve_pending(pending, reply, versions):
    action, query = classify_version_reply(reply)
    if query is None or tuple(versions or ()) != pending.versions or query not in [q for _, q in pending.options]:
        return action.name.lower(), False, None
    found, event = resolve_event(query, versions)
    return action.name.lower(), found, event


def locate(question, registry, fingerprints, *, field_addresses=None):
    """Locate one delimited registered mention and one field in an active request."""
    if not isinstance(question, str) or not question.strip() or len(question) > 512:
        return None, 'invalid_question'
    if _META.search(question) or any(mark in question for mark in '「」“”『』"'):
        return None, 'no_active_lookup'
    fields = [name for name, terms in FIELDS.items() if re.search(terms, question)]
    if not fields:
        return None, 'ordinary_question'
    spans = fingerprints.matching_spans(question, max_name_chars=4)
    if len(spans) != 1 or len(fields) != 1:
        return None, 'missing_or_ambiguous_subject'
    start, end, key = spans[0]
    if ((start and question[start - 1] not in _BOUNDARY and not question[:start].endswith(('请问', '查一下', '核对')))
            or not question[end:].startswith('的')):
        return None, 'name_boundary_uncertain'
    field = fields[0]
    if field_addresses is not None:
        key = field_addresses.get((key, field))
    if key is None or registry.get(key) != field:
        return None, 'no_matching_field'
    return key, 'registered_field'


def reference(question, learned=None, confidence=0., *, threshold=.85):
    text = unicodedata.normalize('NFKC', question)
    number = parse_revision_reference(text)
    if number is not None:
        if number['status'] != 'anchored' or len(_ANCHOR.findall(text)) != 1:
            return None, 'ambiguous_correction'
        return VersionQuery('ordinal', number['number'] + int(number['side'] == 'after')), 'correction_anchor'
    normalized, replaced = _PREVIOUS.subn('上一版', text)
    if replaced > 1:
        return None, 'ambiguous_time'
    explicit = parse_version_query(normalized)
    if explicit is not None:
        if explicit.kind not in ('current', 'ordinal', 'previous') or explicit.known_by is not None:
            return None, 'unsupported_time_coordinate'
        return explicit, 'explicit_time'
    if _ANCHOR.search(normalized) or '分别' in normalized or '还是' in normalized:
        return None, 'ambiguous_time'
    if confidence < threshold or not _SPOKEN.search(text):
        return None, 'uncertain_time'
    if learned == 'current':
        return VersionQuery('current'), 'learned_time'
    if learned == 'before_latest':
        return VersionQuery('previous'), 'learned_time'
    return None, 'unsupported_learned_time'


def resolve_event(request, versions):
    if request is None or not versions:
        return False, None
    if request.kind == 'current':
        return True, None
    if request.kind == 'previous':
        return (True, versions[-2]) if len(versions) > 1 else (False, None)
    if request.kind == 'ordinal' and isinstance(request.coordinate, int):
        if 1 <= request.coordinate <= len(versions):
            return True, versions[request.coordinate - 1]
    return False, None


@torch.inference_mode()
def read_tokens(memory, vocab, key, event, *, similarity=.72, margin=.04):
    vectors = memory.read(key, event)
    if vectors is None:
        return None
    scores, ids = vocab.scores(vectors).topk(2, dim=-1)
    accepted = (scores[:, 0] >= similarity) & ((scores[:, 0] - scores[:, 1]) >= margin)
    tokens = []
    for index, token in enumerate(ids[:, 0].tolist()):
        if not bool(accepted[index]):
            return None
        if token == vocab.eos:
            return tuple(tokens) or None
        tokens.append(token)
    return None


def committed_versions(memory, vocab, key, *, max_events=16):
    events = [time for time, owner in enumerate(memory.owners) if owner == key]
    if len(events) > max_events:
        return None
    versions = []
    previous = None
    for event in events:
        tokens = read_tokens(memory, vocab, key, event)
        if tokens is None:
            return None
        if tokens != previous:
            versions.append(event)
        previous = tokens
    return versions
