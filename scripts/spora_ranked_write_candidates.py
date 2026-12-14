"""Recover distinct verbatim value candidates from the frozen span pointer."""

from train_spora_open_vocab_natural_write import expected, predictions, torch


@torch.no_grad()
def rank_values(head, corpus, limit):
    groups = [[] for _ in corpus.cases]
    width = corpus.offsets.size(1)
    for indices in torch.arange(len(corpus.indices)).split(24):
        _, _, spans = predictions(head, corpus, indices)
        ranked = spans.argsort(dim=1, descending=True, stable=True).cpu()
        counts = spans.isfinite().sum(dim=1).tolist()
        for i, order, count in zip(indices.tolist(), ranked.tolist(), counts, strict=True):
            used = set()
            candidates = []
            for flat in order[:count]:
                start, end = divmod(flat, width)
                left = int(corpus.offsets[i, start, 0])
                right = int(corpus.offsets[i, end, 1])
                value = corpus.rendered[i][left:right]
                if value and value not in used:
                    used.add(value)
                    candidates.append((*corpus.addresses[i], value))
                    if len(candidates) == limit:
                        break
            groups[corpus.indices[i]].append(candidates)
    return groups


def top_values(groups, limit):
    return [tuple(candidate for address in group for candidate in address[:limit]) for group in groups]


def coverage(cases, groups):
    targets = [expected(case) for case in cases]
    return {str(k): sum(gold is not None and gold in choices for gold, choices in
                        zip(targets, top_values(groups, k), strict=True)) for k in (1, 3, 5)}
