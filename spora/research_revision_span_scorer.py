"""Candidate-level classification for role and transfer spans."""

from dataclasses import dataclass
import re

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Candidate:
    start: int
    length: int


class RevisionSpanScorer(nn.Module):
    def __init__(self, width, hidden=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, 5),
        )

    def forward(self, features, valid):
        return self.network(features.float()).masked_fill(~valid.unsqueeze(-1), -torch.inf)


def candidate_matrix(hidden, text=None, max_length=16):
    candidates = []
    features = []
    length = hidden.shape[0]
    punctuation = set('，,、；;。！？!?：:\n ')
    for size in range(1, min(max_length, length) + 1):
        for start in range(length - size + 1):
            end = start + size
            if text is not None and any(character in punctuation for character in text[start:end]):
                continue
            before = hidden[start - 1] if start else torch.zeros_like(hidden[0])
            after = hidden[end] if end < length else torch.zeros_like(hidden[0])
            if text is None:
                surface = torch.zeros(6)
            else:
                surface = torch.tensor((
                    size / max_length,
                    start / max(1, length),
                    end / max(1, length),
                    float(start > 0 and text[start - 1] in punctuation),
                    float(end < len(text) and text[end] in punctuation),
                    float(start == 0),
                ))
            candidates.append(Candidate(start, size))
            features.append(torch.cat((hidden[start], hidden[end - 1], hidden[start:end].mean(0),
                                       before, after, surface)))
    return torch.stack(features), candidates


def span_targets(text, spans, candidates):
    target = torch.zeros(len(candidates), dtype=torch.long)
    for span in spans:
        try:
            index = candidates.index(Candidate(span.start, span.end - span.start))
        except ValueError as error:
            raise ValueError('A revision span exceeds the candidate width') from error
        target[index] = 1 + ('person', 'task', 'item', 'trigger').index(span.kind)
    return target


def complete_role_segments(text, selected):
    """Complete explicit role updates using recognized trigger and segment boundaries."""
    selected = list(selected)
    occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]

    def add(kind, start, end):
        if start >= end or any(start < right and end > left for left, right in occupied):
            return
        selected.append((kind, Candidate(start, end - start)))
        occupied.append((start, end))

    def replace(kind, start, end):
        nonlocal selected, occupied
        selected = [
            item for item in selected
            if item[0] != kind or not (
                start < item[1].start + item[1].length and end > item[1].start
            )
        ]
        occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]
        add(kind, start, end)

    def remove(kind, start, end):
        nonlocal selected, occupied
        selected = [
            item for item in selected
            if item[0] != kind or not (
                start < item[1].start + item[1].length and end > item[1].start
            )
        ]
        occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]

    for kind, trigger in list(selected):
        if kind != 'trigger':
            continue
        value = text[trigger.start:trigger.start + trigger.length]
        if value in ('取消', '不再负责', '不再管'):
            end = min((index for index in range(trigger.start + trigger.length, len(text))
                       if text[index] in '，,、；;。！？!?'), default=len(text))
            task_text = text[trigger.start + trigger.length:end].strip()
            if task_text:
                start = text.index(task_text, trigger.start + trigger.length)
                replace('task', start, start + len(task_text))
        elif value in ('负责', '管', '还负责', '同时负责', '另外负责'):
            clause_end = min((index for index in range(trigger.start + trigger.length, len(text))
                              if text[index] in '，,、；;。！？!?'), default=len(text))
            clause_start = max((text.rfind(mark, 0, trigger.start)
                                for mark in ('，', ',', '、', '；', ';', '。', '！', '？', '!', '?')),
                               default=-1) + 1
            pronoun = any(text[clause_start:trigger.start].rstrip().endswith(value)
                          for value in ('她们', '他们', '她', '他'))
            if (trigger.start - clause_start >= 2
                    and not pronoun
                    and not any(clause_start <= left < trigger.start for left, _ in occupied)):
                add('person', trigger.start - 2, trigger.start)
            task_text = text[trigger.start + trigger.length:clause_end].strip()
            if task_text:
                start = text.index(task_text, trigger.start + trigger.length)
                replace('task', start, start + len(task_text))
        elif value == '换成':
            clause_end = min((index for index in range(trigger.start + trigger.length, len(text))
                              if text[index] in '。！？!?'), default=len(text))
            clause_start = max((text.rfind(mark, 0, trigger.start)
                                for mark in ('，', ',', '、', '；', ';', '。', '！', '？', '!', '?')),
                               default=-1) + 1
            start = trigger.start + trigger.length
            pronoun = any(text[max(0, trigger.start - 8):trigger.start].rstrip().endswith(value)
                          for value in ('她们', '他们', '她', '他'))
            prefix = text[clause_start:trigger.start].strip()
            prefix_start = text.find(prefix, clause_start, trigger.start) if prefix else -1
            leading_person = (
                len(prefix) == 2
                and prefix_start >= 0
                and all('\u3400' <= character <= '\u9fff' for character in prefix)
            )
            boundaries = [index for index in range(start, clause_end) if text[index] in '、，,']
            for segment_index, (segment_start, segment_end) in enumerate(zip(
                    [start, *(index + 1 for index in boundaries)],
                    [*boundaries, clause_end], strict=True)):
                segment = text[segment_start:segment_end]
                leading = len(segment) - len(segment.lstrip())
                trailing = len(segment.rstrip())
                left, right = segment_start + leading, segment_start + trailing
                if left >= right:
                    continue
                if right - left < 3:
                    continue
                if pronoun:
                    remove_people = [
                        item for item in selected if item[0] == 'person'
                        and left <= item[1].start < right
                    ]
                    for _, candidate in remove_people:
                        remove('person', candidate.start, candidate.start + candidate.length)
                    replace('task', left, right)
                elif segment_index == 0 and leading_person:
                    remove_people = [
                        item for item in selected if item[0] == 'person'
                        and left <= item[1].start < right
                    ]
                    for _, candidate in remove_people:
                        remove('person', candidate.start, candidate.start + candidate.length)
                    replace('person', prefix_start, prefix_start + 2)
                    replace('task', left, right)
                else:
                    replace('person', left, left + 2)
                    replace('task', left + 2, right)
    return sorted(selected, key=lambda item: (item[1].start, item[1].length))


def complete_transfer_segments(text, selected):
    """Complete transfer spans and repair punctuation-crossing model guesses."""
    selected = list(selected)
    occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]

    def replace(kind, start, end):
        nonlocal selected, occupied
        selected = [
            item for item in selected
            if item[0] != kind or not (
                start < item[1].start + item[1].length and end > item[1].start
            )
        ]
        occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]
        if start < end and not any(start < right and end > left for left, right in occupied):
            selected.append((kind, Candidate(start, end - start)))
            occupied.append((start, end))

    def remove(kind, start, end):
        nonlocal selected, occupied
        selected = [
            item for item in selected
            if item[0] != kind or not (
                start < item[1].start + item[1].length and end > item[1].start
            )
        ]
        occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]

    def person_at(start, end):
        value = text[start:end]
        return len(value) == 2 and all('\u3400' <= character <= '\u9fff' for character in value)

    for kind, trigger in list(selected):
        if kind != 'trigger':
            continue
        if text[trigger.start:trigger.start + trigger.length] not in {'借给', '交给', '还给', '退回', '交回'}:
            continue
        end = min((index for index in range(trigger.start + trigger.length, len(text))
                   if text[index] in '，,、；;。！？!?'), default=len(text))
        if text[trigger.start:trigger.start + trigger.length] in {'借给', '交给'}:
            ba = text.rfind('把', 0, trigger.start)
            item_start = ba + 1
            if ba >= 0:
                lender_start = ba - 2
                if lender_start >= 0 and person_at(lender_start, ba):
                    replace('person', lender_start, ba)
            if item_start > 0:
                item_end = trigger.start
                while item_end > item_start and text[item_end - 1].isspace():
                    item_end -= 1
                if item_end > item_start:
                    replace('item', item_start, item_end)
        else:
            clause_start = max(text.rfind(value, 0, trigger.start)
                               for value in ('，', ',', '；', ';', '。')) + 1
            item_end = trigger.start
            ba = text.rfind('把', clause_start, trigger.start)
            item_start = ba + 1 if ba >= 0 else clause_start
            while item_start < item_end and text[item_start].isspace():
                item_start += 1
            while item_end > item_start and text[item_end - 1].isspace():
                item_end -= 1
            suffix = '已经'
            if text[item_end - len(suffix):item_end] == suffix:
                item_end -= len(suffix)
            if item_end > item_start:
                replace('item', item_start, item_end)
        start = trigger.start + trigger.length
        while start < end and text[start].isspace():
            start += 1
        pronoun = any(text.startswith(value, start) for value in ('她们', '他们', '她', '他'))
        remove('person', start, min(start + 3, end))
        if not pronoun and start + 2 <= end and person_at(start, start + 2):
            replace('person', start, start + 2)
    return sorted(selected, key=lambda item: (item[1].start, item[1].length))


def complete_lexical_triggers(text, selected):
    """Add closed-vocabulary relation markers before grammar completion."""
    selected = list(selected)
    occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]
    triggers = ('同时负责', '另外负责', '不再负责', '还负责', '不再管', '负责', '管',
                '取消', '换成', '借给', '交给', '还给', '退回', '交回', '接替')
    for trigger in triggers:
        for match in re.finditer(re.escape(trigger), text):
            start, end = match.span()
            if trigger == '管' and (
                (start > 0 and text[start - 1] in '保经主照看托分接代掌监')
                or text[start + 1:start + 2] in {'理', '辖'}
            ):
                continue
            if any(kind == 'trigger' and candidate.start == start and candidate.start + candidate.length == end
                   for kind, candidate in selected):
                continue
            selected = [
                item for item in selected
                if item[0] == 'trigger' or not (
                    start < item[1].start + item[1].length and end > item[1].start
                )
            ]
            occupied = [(candidate.start, candidate.start + candidate.length) for _, candidate in selected]
            selected.append(('trigger', Candidate(start, end - start)))
            occupied.append((start, end))
    return sorted(selected, key=lambda item: (item[1].start, item[1].length))


def decode(scores, candidates, text, thresholds):
    probabilities = scores.softmax(-1)
    if not isinstance(thresholds, (tuple, list)):
        thresholds = (thresholds,) * 4
    if len(thresholds) != 4:
        raise ValueError('Expected one confidence threshold per span type')
    thresholds = list(thresholds)
    thresholds[3] = min(thresholds[3], .5)
    selected_scores = probabilities[:, 1:] - torch.tensor(thresholds)
    ranked = selected_scores.amax(-1).argsort(descending=True)
    selected = []
    for index in ranked.tolist():
        kind_index = int(selected_scores[index].argmax())
        if float(selected_scores[index, kind_index]) < 0:
            break
        candidate = candidates[index]
        start, end = candidate.start, candidate.start + candidate.length
        kind = ('person', 'task', 'item', 'trigger')[kind_index]
        if kind == 'trigger' and text[start:end] not in {
                '负责', '管', '取消', '换成', '借给', '交给', '还给', '退回', '交回', '接替'}:
            continue
        if any(start < existing.start + existing.length and end > existing.start
               for _, existing in selected):
            continue
        selected.append((kind, Candidate(start, candidate.length)))
    selected = complete_lexical_triggers(text, selected)
    return complete_transfer_segments(text, complete_role_segments(text, selected))
