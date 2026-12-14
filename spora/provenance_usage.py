"""Observable overlap between retrieved provenance evidence and an answer."""


def normalize_text(text):
    if not isinstance(text, str):
        raise TypeError('Provenance usage text must be a string')
    return ''.join(character.lower() for character in text if character.isalnum())


def ngram_set(text, size=3):
    if type(size) is not int or size < 2:
        raise ValueError('N-gram size must be at least two')
    normalized = normalize_text(text)
    return {
        normalized[index:index + size]
        for index in range(max(0, len(normalized) - size + 1))
    }


def provenance_usage(answer, evidence_texts, *, size=3, used_threshold=0.2):
    if not isinstance(answer, str):
        raise ValueError('Answer must be text')
    if not isinstance(evidence_texts, (list, tuple)):
        raise ValueError('Evidence texts must be a sequence')
    if any(not isinstance(text, str) for text in evidence_texts):
        raise ValueError('Evidence texts must contain strings')
    if not 0 <= used_threshold <= 1:
        raise ValueError('Used threshold must be between zero and one')
    answer_grams = ngram_set(answer, size)
    per_evidence = []
    for evidence in evidence_texts:
        evidence_grams = ngram_set(evidence, size)
        coverage = (
            len(answer_grams & evidence_grams) / len(evidence_grams)
            if evidence_grams
            else 0.0
        )
        per_evidence.append({
            'coverage': coverage,
            'exact': normalize_text(evidence) in normalize_text(answer),
        })
    maximum = max(
        (row['coverage'] for row in per_evidence),
        default=0.0,
    )
    return {
        'max_evidence_coverage': maximum,
        'mean_evidence_coverage': (
            sum(row['coverage'] for row in per_evidence)
            / len(per_evidence)
            if per_evidence
            else 0.0
        ),
        'exact_evidence_contained': any(
            row['exact']
            for row in per_evidence
        ),
        'evidence_used_threshold': maximum >= used_threshold,
        'per_evidence': per_evidence,
    }
