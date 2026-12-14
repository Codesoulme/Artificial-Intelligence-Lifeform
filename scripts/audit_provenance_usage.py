"""Audit how much retrieved provenance evidence appears in saved answers."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.provenance import FACTS
from spora.provenance_usage import provenance_usage


FACT_TEXT = {fact['id']: fact['text'] for fact in FACTS}


def audit(path, *, section=None, evidence_map=None):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if section is not None:
        payload = payload.get(section)
        if not isinstance(payload, dict):
            raise ValueError('Requested result section is missing')
    rows = payload.get('rows')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Result rows are missing')
    result_rows = []
    for row in rows:
        fact_ids = row.get('provenance_facts')
        if not fact_ids and evidence_map is not None:
            fact_ids = evidence_map.get(row.get('id'), [])
        if not isinstance(fact_ids, list):
            raise ValueError('Provenance fact ids are invalid')
        evidence = [FACT_TEXT[fact_id] for fact_id in fact_ids]
        usage = provenance_usage(row['answer'], evidence)
        result_rows.append({
            'id': row.get('id'),
            'mode': row.get('mode'),
            'provenance_facts': fact_ids,
            **usage,
        })
    return {
        'path': str(path),
        'section': section,
        'rows': result_rows,
        'summary': {
            'rows': len(result_rows),
            'rows_with_evidence': sum(
                bool(row['provenance_facts'])
                for row in result_rows
            ),
            'evidence_used_threshold': sum(
                row['evidence_used_threshold']
                for row in result_rows
            ),
            'exact_evidence_contained': sum(
                row['exact_evidence_contained']
                for row in result_rows
            ),
            'mean_max_coverage': statistics.mean(
                row['max_evidence_coverage']
                for row in result_rows
            ),
            'median_max_coverage': statistics.median(
                row['max_evidence_coverage']
                for row in result_rows
            ),
        },
        'limitations': [
            'Character n-gram overlap is an observable surface metric.',
            'Paraphrase coverage does not prove semantic correctness.',
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--section')
    parser.add_argument('--evidence-data', type=Path)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError(options.output)
    evidence_map = None
    if options.evidence_data is not None:
        evidence_payload = json.loads(
            options.evidence_data.read_text(encoding='utf-8')
        )
        stem = options.evidence_data.stem
        evidence_map = {
            f'{stem}-{index}': example.get('evidence_fact_ids', [])
            for index, example in enumerate(evidence_payload['examples'])
        }
    result = {
        'format': 'spora-provenance-usage-audit-v1',
        'inputs': [
            audit(
                path,
                section=options.section,
                evidence_map=evidence_map,
            )
            for path in options.input
        ],
    }
    options.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        row['path']: row['summary']
        for row in result['inputs']
    }, ensure_ascii=False))
