"""Token-level constraint-family span tagger."""

from dataclasses import dataclass

import torch
from torch import nn

from .language_training import atomic_save


FAMILIES = ('numbered', 'max_chars', 'forbidden', 'contains', 'ends', 'no_punctuation')
LABELS = ('O',) + tuple(
    label for family in FAMILIES for label in (f'B-{family}', f'I-{family}')
)
FORMAT = 'spora-constraint-family-tagger-v1'


class FamilyTagger(nn.Module):
    def __init__(self, width, hidden=128):
        super().__init__()
        self.conv = nn.Conv1d(width, hidden, kernel_size=3, padding=1)
        self.output = nn.Linear(hidden, len(LABELS))

    def forward(self, embeddings, mask):
        values = embeddings.float().transpose(1, 2)
        values = torch.relu(self.conv(values)).transpose(1, 2)
        logits = self.output(values)
        return logits.masked_fill(~mask[..., None], -1e4)


@dataclass
class FamilyTaggerRuntime:
    model: FamilyTagger
    embedding_sha256: str

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != FORMAT or tuple(payload.get('labels', ())) != LABELS:
            raise ValueError('Invalid constraint-family tagger')
        width = payload['state']['conv.weight'].shape[1]
        model = FamilyTagger(width)
        model.load_state_dict(payload['state'])
        model.eval().requires_grad_(False)
        return cls(model=model, embedding_sha256=payload['embedding_sha256'])

    @torch.inference_mode()
    def predict_families(self, embedding, tokenizer, text):
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids = encoded['input_ids']
        if not ids:
            return []
        vectors = embedding[torch.tensor(ids, device=embedding.device)].detach().cpu()
        logits = self.model(
            vectors[None].float(),
            torch.ones(1, len(ids), dtype=torch.bool),
        )[0]
        tags = [LABELS[index] for index in logits.argmax(-1).tolist()]
        return decode_family_spans(tags)


def decode_family_spans(tags):
    spans = []
    current_family = None
    start = None
    for index, tag in enumerate(tags):
        if tag.startswith('B-'):
            if current_family is not None:
                spans.append((current_family, start, index - 1))
            current_family = tag[2:]
            start = index
        elif tag.startswith('I-') and current_family == tag[2:]:
            continue
        else:
            if current_family is not None:
                spans.append((current_family, start, index - 1))
            current_family = None
            start = None
    if current_family is not None:
        spans.append((current_family, start, len(tags) - 1))
    return spans


def save_family_tagger(path, model, embedding_sha256):
    atomic_save({
        'format': FORMAT,
        'labels': LABELS,
        'embedding_sha256': embedding_sha256,
        'state': {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, path)
