"""Pairwise candidate preference data and a lightweight hashed ranker."""

from hashlib import blake2b
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from spora.candidate_rubric import candidate_difference, score_candidate
from spora.provenance_router import hashed_features


FORMAT = 'spora-candidate-preference-ranker-v2'
FIXED_FEATURES = 16


def preference_pairs(events):
    if not isinstance(events, list):
        raise ValueError('Events must be a list')
    experiences = {
        event.get('id'): event
        for event in events
        if event.get('kind') == 'value_experience'
    }
    pairs = []
    for event in events:
        if event.get('kind') != 'candidate_choice':
            continue
        candidates = event.get('candidates')
        selected = event.get('selected_index')
        if (
            not isinstance(candidates, list)
            or len(candidates) < 2
            or type(selected) is not int
            or not 0 <= selected < len(candidates)
            or any(not isinstance(candidate, str) or not candidate for candidate in candidates)
        ):
            continue
        experience = experiences.get(event.get('experience_id'), {})
        question = experience.get('user_input', '')
        self_state = experience.get('self_state') is True
        if not isinstance(question, str) or not question.strip():
            continue
        for index, rejected in enumerate(candidates):
            if index == selected:
                continue
            difference = candidate_difference(
                question,
                candidates[selected],
                rejected,
                self_state=self_state,
            )
            pairs.append({
                'experience_id': event.get('experience_id'),
                'question': question,
                'self_state': self_state,
                'chosen': candidates[selected],
                'rejected': rejected,
                'selected_index': selected,
                'rejected_index': index,
                'material': difference['material'],
                'material_reasons': difference['reasons'],
                'score_delta': difference['score_delta'],
                'character_delta': difference['character_delta'],
                'label_agreement': (
                    event.get('rubric_selected_index') is None
                    or selected == event.get('rubric_selected_index')
                ),
                'rubric_prefers_chosen': difference['score_delta'] > 0,
            })
    return pairs


def candidate_preference_features(
    question,
    candidate,
    *,
    self_state=False,
    hash_bins=128,
):
    if type(hash_bins) is not int or hash_bins < 16:
        raise ValueError('Preference hash bins are invalid')
    detail = score_candidate(
        question,
        candidate,
        self_state=self_state,
    )
    normalized = ''.join(candidate.split())
    fixed = torch.tensor([
        detail['question_overlap'],
        min(detail['characters'] / 200.0, 1.0),
        float(detail['characters'] < 12),
        float(20 <= detail['characters'] <= 180),
        float(bool(detail['boilerplate_markers'])),
        min(len(detail['generic_markers']) / 3.0, 1.0),
        min(len(detail['refusal_markers']) / 2.0, 1.0),
        float(detail['direct_loop']),
        detail['repeated_4gram_fraction'],
        min(detail['max_repeated_line_count'] / 4.0, 1.0),
        min(len(detail['self_choice_markers']) / 2.0, 1.0),
        float(self_state and bool(detail['self_choice_markers'])),
        float('我' in candidate),
        float(bool(normalized) and normalized[-1] in '。！？.!?'),
        float('\n' in candidate),
        (
            len(set(normalized)) / len(normalized)
            if normalized
            else 0.0
        ),
    ])
    lexical = hashed_features(
        candidate,
        hash_bins,
        ngram_sizes=(2, 3),
    )
    return torch.cat((fixed, 0.2 * lexical))


def split_pairs(pairs, *, dev_fraction=0.2):
    if (
        not isinstance(pairs, list)
        or not 0 < dev_fraction < 1
    ):
        raise ValueError('Pair split inputs are invalid')
    threshold = int(dev_fraction * 256)
    train, dev = [], []
    for pair in pairs:
        identity = str(pair.get('experience_id', ''))
        digest = blake2b(identity.encode('utf-8'), digest_size=1).digest()[0]
        (dev if digest < threshold else train).append(pair)
    return train, dev


class CandidatePreferenceRanker:
    def __init__(self, weight):
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 1
            or not weight.is_floating_point()
            or not bool(torch.isfinite(weight).all())
        ):
            raise ValueError('Preference ranker weight is invalid')
        self.weight = weight.detach().float().cpu()

    @property
    def dimensions(self):
        return self.weight.numel() - FIXED_FEATURES

    def score(self, question, text, *, self_state=False):
        features = candidate_preference_features(
            question,
            text,
            self_state=self_state,
            hash_bins=self.dimensions,
        )
        return float(features @ self.weight)

    def choose(self, question, candidates, *, self_state=False):
        if (
            not isinstance(candidates, (list, tuple))
            or not candidates
            or any(not isinstance(candidate, str) for candidate in candidates)
        ):
            raise ValueError('Candidate inventory is invalid')
        scores = [
            self.score(question, candidate, self_state=self_state)
            for candidate in candidates
        ]
        index = max(range(len(candidates)), key=lambda row: scores[row])
        return index, scores

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'format': FORMAT,
            'weight': self.weight,
        }, path)

    @classmethod
    def load(cls, path):
        payload = torch.load(
            Path(path),
            map_location='cpu',
            weights_only=True,
        )
        if not isinstance(payload, dict) or payload.get('format') != FORMAT:
            raise ValueError('Unsupported candidate preference ranker')
        return cls(payload['weight'])


def train_preference_ranker(
    pairs,
    *,
    dimensions=128,
    epochs=240,
    learning_rate=0.08,
    l2=0.001,
    seed=71395,
):
    if not isinstance(pairs, list) or not pairs:
        raise ValueError('Preference pairs are required')
    if (
        type(dimensions) is not int
        or dimensions < 16
        or type(epochs) is not int
        or epochs < 1
        or learning_rate <= 0
        or l2 < 0
    ):
        raise ValueError('Preference training settings are invalid')
    chosen = torch.stack([
        candidate_preference_features(
            pair.get('question', ''),
            pair['chosen'],
            self_state=pair.get('self_state') is True,
            hash_bins=dimensions,
        )
        for pair in pairs
    ])
    rejected = torch.stack([
        candidate_preference_features(
            pair.get('question', ''),
            pair['rejected'],
            self_state=pair.get('self_state') is True,
            hash_bins=dimensions,
        )
        for pair in pairs
    ])
    weight = torch.zeros(
        dimensions + FIXED_FEATURES,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([weight], lr=learning_rate)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        difference = chosen @ weight - rejected @ weight
        loss = -F.logsigmoid(difference).mean()
        loss = loss + l2 * weight.square().sum()
        loss.backward()
        optimizer.step()
    model = CandidatePreferenceRanker(weight.detach())
    ranking = pairwise_accuracy(model, pairs)
    return model, ranking


def pairwise_accuracy(model, pairs):
    if not isinstance(model, CandidatePreferenceRanker):
        raise TypeError('Candidate preference ranker required')
    if not pairs:
        return 0.0
    correct = sum(
        model.score(
            pair.get('question', ''),
            pair['chosen'],
            self_state=pair.get('self_state') is True,
        ) > model.score(
            pair.get('question', ''),
            pair['rejected'],
            self_state=pair.get('self_state') is True,
        )
        for pair in pairs
    )
    return correct / len(pairs)


def choice_accuracy(model, events):
    if not isinstance(model, CandidatePreferenceRanker):
        raise TypeError('Candidate preference ranker required')
    experiences = {
        event.get('id'): event
        for event in events
        if event.get('kind') == 'value_experience'
    }
    selected = []
    correct = 0
    for event in events:
        if event.get('kind') != 'candidate_choice':
            continue
        experience = experiences.get(event.get('experience_id'), {})
        question = experience.get('user_input', '')
        candidates = event.get('candidates')
        expected = event.get('selected_index')
        if (
            not question
            or not isinstance(candidates, list)
            or not candidates
            or type(expected) is not int
        ):
            continue
        actual, scores = model.choose(
            question,
            candidates,
            self_state=experience.get('self_state') is True,
        )
        selected.append({
            'experience_id': event.get('experience_id'),
            'expected': expected,
            'actual': actual,
            'scores': scores,
        })
        correct += actual == expected
    return {
        'events': len(selected),
        'correct': correct,
        'accuracy': correct / len(selected) if selected else 0.0,
        'rows': selected,
    }
