"""Check whether a fixed score threshold separates recorded write outcomes.

This retrospective check cannot simulate alternative sequential memory states.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/deepseek-spora-general-locator-transaction-20261116/result.json'
OUT = ROOT / 'runs/deepseek-spora-type-threshold-audit-20261116.json'


def analyze(rows):
    positive, false_history = [], []
    for row in rows:
        score = row['observed'].get('person_probability')
        if score is None:
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid recorded probability')
        if row['score'].get('correct_current_write') is True:
            positive.append(float(score))
        if row['score'].get('false_history_recorded') is True:
            false_history.append(float(score))
    if not positive or not false_history:
        raise ValueError('Need both recorded correct writes and false history events')
    lowest_positive = min(positive)
    highest_false = max(false_history)
    # A threshold accepts score >= threshold, so false rejection requires t > false score.
    return {'correct_write_scores': positive, 'false_history_scores': false_history,
            'minimum_correct_score': lowest_positive, 'maximum_false_score': highest_false,
            'single_threshold_can_preserve_all_correct_and_block_all_false': highest_false < lowest_positive,
            'recorded_correct_lost_if_block_all_false': sum(score <= highest_false for score in positive)}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    result = analyze(source['rows'])
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != before:
        raise ValueError('Recorded source changed')
    result.update({'source_sha256': before,
                   'limitations': ['Retrospective analysis of recorded fixed scores; no alternative transaction replay.',
                                   'Inputs and models were previously examined; samples are small and sequential.',
                                   'Threshold is applied only to the recorded type probability, not other features or guards.',
                                   'A person score cannot resolve whether two names refer to the same person.']})
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
