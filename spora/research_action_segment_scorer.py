"""Score entire action spans and decode a nonoverlapping subset."""

import torch
from torch import nn
from torch.nn import functional as F

from spora.research_action_spans import ACTS, ActionSpan


class ActionSegmentScorer(nn.Module):
    def __init__(self, width, max_span):
        super().__init__()
        if max_span < 1:
            raise ValueError('Action spans need a positive maximum length')
        self.max_span = max_span
        self.tokens = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU())
        self.length = nn.Embedding(max_span, 8)
        self.score = nn.Sequential(nn.Linear(104, 48), nn.GELU(), nn.Linear(48, len(ACTS)+1))

    def forward(self, features, present):
        state = self.tokens(features).masked_fill(~present.unsqueeze(-1), 0.)
        batch, tokens, _ = state.shape
        starts = torch.arange(tokens, device=state.device)
        widths = torch.arange(1, self.max_span+1, device=state.device)
        stop = starts[:,None] + widths[None,:]
        valid = stop[None,:,:] <= present.sum(-1)[:,None,None]
        index = (stop-1).clamp(max=tokens-1)
        prefix = F.pad(state.cumsum(1), (0,0,1,0))
        average = (prefix[:,stop.clamp(max=tokens)] - prefix[:,starts,None]) / widths[None,None,:,None]
        left = state[:,:,None,:].expand(-1,-1,self.max_span,-1)
        size = self.length(widths-1)[None,None].expand(batch,tokens,-1,-1)
        return self.score(torch.cat((left,state[:,index],average,size), dim=-1)), valid


def select_action_segments(scores, offsets, *, threshold=0., nonoverlap=True):
    """Choose spans with positive gain over background, optionally by interval scheduling."""
    if scores.ndim != 3 or len(offsets) > scores.shape[0] or scores.shape[-1] != len(ACTS)+1:
        raise ValueError('Expected one span-class score for each start and width')
    count = len(offsets)
    gains, tags = (scores[..., 1:] - scores[..., :1]).max(-1)
    gains, tags = gains.tolist(), tags.tolist()
    by_end = [[] for _ in range(count+1)]
    for left in range(count):
        for width, score in enumerate(gains[left][:count-left], 1):
            if score > threshold:
                by_end[left+width].append((left, score-threshold, tags[left][width-1]))
    if not nonoverlap:
        return [ActionSpan(ACTS[tag], offsets[start][0], offsets[end-1][1])
                for end, choices in enumerate(by_end) for start,_,tag in choices]
    values, paths = [0.]*(count+1), [()]*(count+1)
    for end in range(1,count+1):
        values[end], paths[end] = values[end-1], paths[end-1]
        for start, gain, tag in by_end[end]:
            if values[start] + gain > values[end]:
                values[end] = values[start] + gain
                paths[end] = (*paths[start], (start,end,tag))
    return [ActionSpan(ACTS[tag], offsets[start][0], offsets[end-1][1]) for start,end,tag in paths[-1]]
