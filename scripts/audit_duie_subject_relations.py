"""Summarize subject labels in a pinned DuIE mirror without exporting text."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runs/open-base-deps'))

import pyarrow.parquet as parquet

SOURCE = ROOT / 'runs/duie-validation-2efa75f1.parquet'
SOURCE_SHA = '6e42cee7be5f261b9aedbcf5720bdc194aea78567de9e7a457fbc205abb8066e'
OUT = ROOT / 'runs/duie-subject-relation-audit-20261116.json'
PERSON_TYPES = {'人物', '历史人物'}
ORG_TYPES = {'企业', '机构'}


def audit(rows):
    counts, subject_types, predicates = Counter(), Counter(), Counter()
    for row in rows:
        counts['rows'] += 1
        text, facts = row.get('text'), row.get('spo_list')
        if not isinstance(text, str) or not isinstance(facts, list):
            counts['invalid_row'] += 1
            continue
        counts['multiple_facts'] += int(len(facts) > 1)
        valid_subjects = set()
        categories = set()
        for fact in facts:
            counts['facts'] += 1
            subject = fact.get('subject')
            kind = fact.get('subject_type')
            relation = fact.get('predicate')
            obj = fact.get('object')
            if not all(isinstance(value, str) and value for value in (subject, kind, relation, obj)):
                counts['invalid_fact'] += 1
                continue
            subject_types[kind] += 1
            predicates[relation] += 1
            occurrences = text.count(subject)
            counts['subject_missing'] += int(occurrences == 0)
            counts['subject_once'] += int(occurrences == 1)
            counts['subject_multiple'] += int(occurrences > 1)
            counts['object_present'] += int(obj in text)
            if occurrences:
                valid_subjects.add(subject)
            categories.add('person' if kind in PERSON_TYPES else 'organization' if kind in ORG_TYPES else 'other')
        counts['multiple_distinct_subjects'] += int(len(valid_subjects) > 1)
        counts['mixed_subject_categories'] += int(len(categories) > 1)
        if len(valid_subjects) == 1 and len(categories) == 1:
            category = next(iter(categories))
            if category in ('person', 'organization'):
                subject = next(iter(valid_subjects))
                counts['single_unique_' + category] += int(text.count(subject) == 1)
    return {'counts': dict(counts), 'subject_types': dict(subject_types.most_common()),
            'predicates_top20': dict(predicates.most_common(20))}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if before != SOURCE_SHA:
        raise ValueError('Source digest mismatch')
    table = parquet.read_table(SOURCE)
    result = audit(table.to_pylist())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != before:
        raise ValueError('Source changed')
    result.update({'source_sha256': before,
                   'source': 'xusenlin/duie@2efa75f1087ac76dc82534a615a9467b0e9b9d8e validation',
                   'limitations': ['Mirror card does not state a license; source text rights remain unverified.',
                                   'Labels may omit facts or entities; occurrence counts are not annotation quality.',
                                   'Single annotated subject does not mean an unambiguous real person or write target.',
                                   'Repeated occurrences are counted as substrings; aliases and overlapping names are unresolved.',
                                   'No training, model evaluation, or raw text export performed.']})
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result['counts'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
