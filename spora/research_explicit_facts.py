"""Strict parsing for explicitly declared external fact payloads."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


FACT_PAYLOAD_FORMAT = 'spora-explicit-facts-v1'
MAX_PAYLOAD_BYTES = 256 * 1024
MAX_FACTS = 64
MAX_EVIDENCE_CHARS = 2000
MAX_VALUE_CHARS = 512

_FACT_NAME = re.compile(r'[\w.:-]+', re.UNICODE)
_FENCED_PAYLOAD = re.compile(
    r'```spora-facts[ \t]*\r?\n(.*?)\r?\n```',
    re.IGNORECASE | re.DOTALL,
)
_COMMENT_PAYLOAD = re.compile(
    r'<!--\s*spora-facts\s*[:=]?\s*(.*?)\s*-->',
    re.IGNORECASE | re.DOTALL,
)
_FRONT_MATTER_PAYLOAD = re.compile(
    r'\A---[ \t]*\r?\nspora-facts[ \t]*:[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)',
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class ExplicitFact:
    fact: str
    value: bool | int | float | str | None
    evidence: str


def _normalize_evidence(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\x00', '')
    text = re.sub(r'[ \t\f\v]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    return text.strip()


def _validate_fact_name(value):
    if not isinstance(value, str):
        raise ValueError('Fact name must be a string')
    if value != value.strip():
        raise ValueError('Invalid explicit fact name')
    value = value.strip()
    if (
        not value
        or len(value) > 128
        or not _FACT_NAME.fullmatch(value)
    ):
        raise ValueError('Invalid explicit fact name')
    return value


def _validate_value(value):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('Explicit fact numbers must be finite')
        return value
    if isinstance(value, str):
        if len(value) > MAX_VALUE_CHARS:
            raise ValueError('Explicit fact string value exceeds limit')
        return value
    raise ValueError('Explicit fact value must be a JSON scalar')


def validate_explicit_fact(fact):
    if not isinstance(fact, ExplicitFact):
        raise ValueError('Explicit facts must use ExplicitFact records')
    name = _validate_fact_name(fact.fact)
    value = _validate_value(fact.value)
    evidence = _normalize_evidence(fact.evidence)
    if not evidence or len(evidence) > MAX_EVIDENCE_CHARS:
        raise ValueError('Explicit fact evidence is empty or exceeds limit')
    return ExplicitFact(name, value, evidence)


def parse_fact_payload(payload):
    """Parse one strict JSON fact payload without inferring facts from prose."""
    if not isinstance(payload, dict):
        raise ValueError('Explicit fact payload must be a JSON object')
    unknown = set(payload) - {'format', 'facts'}
    if unknown:
        raise ValueError('Explicit fact payload contains unknown fields')
    if payload.get('format', FACT_PAYLOAD_FORMAT) != FACT_PAYLOAD_FORMAT:
        raise ValueError('Unsupported explicit fact payload format')
    rows = payload.get('facts')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Explicit fact payload must contain a nonempty facts list')
    if len(rows) > MAX_FACTS:
        raise ValueError('Explicit fact payload contains too many facts')

    facts = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'fact', 'value', 'evidence'}:
            raise ValueError('Each explicit fact needs fact, value, and evidence')
        fact = validate_explicit_fact(
            ExplicitFact(row['fact'], row['value'], row['evidence'])
        )
        if fact.fact in seen:
            raise ValueError('Explicit fact payload contains duplicate fact names')
        seen.add(fact.fact)
        facts.append(fact)
    return tuple(facts)


def load_fact_payload_file(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Explicit fact metadata path is not a file')
    raw = path.read_bytes()
    if len(raw) > MAX_PAYLOAD_BYTES:
        raise ValueError('Explicit fact metadata exceeds size limit')
    try:
        payload = json.loads(raw.decode('utf-8-sig'))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Explicit fact metadata must be UTF-8 JSON') from error
    return parse_fact_payload(payload)


def extract_embedded_fact_payload(text):
    """Extract one explicit fact block and return it with the visible text."""
    if not isinstance(text, str):
        raise ValueError('External source text must be a string')
    matches = []
    for pattern in (_FENCED_PAYLOAD, _COMMENT_PAYLOAD, _FRONT_MATTER_PAYLOAD):
        matches.extend(pattern.finditer(text))
    if not matches:
        return None, text
    if len(matches) != 1:
        raise ValueError('External source contains multiple explicit fact blocks')
    match = matches[0]
    payload_text = match.group(1).strip()
    if not payload_text:
        raise ValueError('Explicit fact block is empty')
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as error:
        raise ValueError('Explicit fact block must contain valid JSON') from error
    visible = (text[:match.start()] + text[match.end():]).strip()
    return payload, visible


def parse_explicit_facts_with_source(text):
    """Return explicit facts and the decoded text used to verify their evidence."""
    if not isinstance(text, str):
        return None, None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, None
    if isinstance(payload, dict) and 'facts' in payload:
        return parse_fact_payload(payload), text
    output = payload.get('output') if isinstance(payload, dict) else None
    if not isinstance(output, str):
        return None, None
    try:
        nested = json.loads(output)
    except json.JSONDecodeError:
        return None, None
    if isinstance(nested, dict) and 'facts' in nested:
        return parse_fact_payload(nested), output
    return None, None


def parse_explicit_facts_from_json_text(text):
    """Read facts only when the text or its JSON output field is explicit JSON."""
    facts, _ = parse_explicit_facts_with_source(text)
    return facts


def validate_fact_evidence(facts, source_text):
    """Require every fact evidence excerpt to occur in its source material."""
    normalized_source = _normalize_evidence(source_text)
    validated = []
    for fact in facts:
        fact = validate_explicit_fact(fact)
        if fact.evidence not in normalized_source:
            raise ValueError(
                f'Explicit fact evidence is not present in the source: {fact.fact}'
            )
        validated.append(fact)
    return tuple(validated)
