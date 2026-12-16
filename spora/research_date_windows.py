"""Punctuation-independent date views for isolated two-date retrieval studies."""
import torch


def windows(text):
    if text.count('甲日') != 1 or text.count('乙日') != 1 or '【日期】' in text:
        raise ValueError('Expected two distinct date markers')
    clean = text.translate(str.maketrans('', '', '，,。！？.!?；;、'))
    result = []
    for focus, other in [('甲日', '乙日'), ('乙日', '甲日')]:
        left, right = clean.replace(other, '日期').split(focus)
        result.append(left[-4:] + '【日期】' + right[:6])
    return result


def lexical_features(texts, keep):
    """Unigrams and bigrams on each side; only active examples define the vocabulary."""
    def terms(text):
        return {(side, s[i:i+n]) for side, s in enumerate(text.split('【日期】'))
                for n in (1, 2) for i in range(len(s)-n+1)}

    pairs = [[terms(s) for s in windows(t)] for t in texts]
    vocab = sorted({key for i in keep for side in pairs[i] for key in side})
    if not vocab:
        raise ValueError('No training context')
    columns = {k: i for i, k in enumerate(vocab)}
    x = torch.zeros(len(pairs), 2, len(vocab))
    for i, pair in enumerate(pairs):
        for j, context in enumerate(pair):
            for key in context & columns.keys():
                x[i, j, columns[key]] = 1
    return torch.nn.functional.normalize(x, dim=-1), vocab
