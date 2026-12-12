"""Create v5b by correcting only two v5 scoring predicates; questions stay fixed."""

import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/spora-open-chat-heldout-v5-20261212.json'
OUTPUT = ROOT / 'data/spora-open-chat-heldout-v5b-scoring-fix-20261212.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    payload = copy.deepcopy(json.loads(SOURCE.read_text(encoding='utf-8')))
    scenarios = {scenario['name']: scenario for scenario in payload['scenarios']}

    ambiguous = scenarios['ambiguous_delete']['turns']
    ambiguous[0]['required'] = ['哪份|哪个|文件名|请说明.*文件|确认.*文件']
    ambiguous[0]['forbidden'] = ['为什么', '已删除', '已经删除']
    ambiguous[1]['required'] = ['核对|备份|确认', '旧报告']
    ambiguous[1]['forbidden'] = ['已确认', '已删除', '已经删除']

    season = scenarios['season_explanation']['turns'][0]
    season['required'] = ['倾斜|地轴', '公转|绕太阳']
    season['forbidden'] = ['离太阳远近', '到太阳的距离']

    payload['scope'] = (
        'Scoring-only correction of v5 after manual output inspection. '
        'Questions and model generations are unchanged; only two predicate sets are stricter.'
    )
    payload['scoring_correction'] = {
        'source': str(SOURCE.relative_to(ROOT)).replace('\\', '/'),
        'source_sha256': digest(SOURCE),
        'changed_scenarios': ['ambiguous_delete', 'season_explanation'],
        'reason': 'Prevent why/which and confirmed/explained false positives; reject distance-based season causation.',
    }
    return payload


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    payload = build()
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(payload['scoring_correction'], ensure_ascii=False))


if __name__ == '__main__':
    main()
