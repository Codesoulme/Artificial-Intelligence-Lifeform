"""Check native text and paired fixed-submit turns against sealed growth cases."""

from hashlib import sha256
import json
from pathlib import Path

from .generative_ui_protocol import extract_generative_ui, find_declared_action


def _response(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('Missing model output')
    parts = extract_generative_ui(raw)
    if (parts.error or '```spora-ui' in parts.text.lower()
            or extract_generative_ui(parts.text).spec is not None):
        raise ValueError('Invalid or ambiguous output')
    return parts


def _buttons(raw, expected, presentation=None):
    parts = _response(raw)
    if not parts.spec:
        raise ValueError('Missing model UI')
    if presentation is not None:
        root = parts.spec.root
        if (bool(parts.text.strip()) != (presentation['mode'] == 'mixed')
                or root.type != presentation['layout']
                or any(node.type != 'button' for node in root.children)):
            raise ValueError('Unexpected presentation')
    actual = {}
    stack = [parts.spec.root]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.children))
        if node.type != 'button' and not node.actions:
            continue
        if node.type != 'button' or len(node.actions) != 1:
            raise ValueError('Expected fixed buttons')
        action = node.actions[0]
        intent = action.payload.get('intent')
        if (action.kind != 'submit' or set(action.payload) != {'intent'}
                or not isinstance(intent, str) or not intent.strip() or intent in actual
                or action.label != node.props['label']):
            raise ValueError('Ambiguous control')
        actual[intent] = action.label
    if actual != expected:
        raise ValueError('Unexpected controls')
    if presentation is not None:
        order = [k for k in presentation['order'] if k in expected]
        if list(actual) != order:
            raise ValueError('Unexpected button order')
    return parts


def _pair(task, row, recovery):
    controls = task['buttons']
    if (not isinstance(controls, dict) or len(controls) < 2
            or len(set(controls.values())) != len(controls)):
        raise ValueError('Need distinct controls')
    presentation = task.get('presentation')
    if 'presentation' in task:
        if (not isinstance(presentation, dict) or set(presentation) != {'mode', 'layout', 'order'}
                or presentation['mode'] not in ('ui', 'mixed')
                or presentation['layout'] not in ('row', 'col')
                or not isinstance(presentation['order'], list)
                or len(presentation['order']) != len(controls)
                or set(presentation['order']) != set(controls)):
            raise ValueError('Invalid presentation task')
    first = _buttons(row['initial'], controls, presentation)
    click = find_declared_action(first.spec, row['node'], row['action'])
    if click.payload['intent'] != task['click']:
        raise ValueError('Unexpected action')
    remaining = dict(controls)
    del remaining[task['click']]
    for key, applied, expected in [('unchanged', False, controls), ('changed', True, remaining)]:
        branch = row[key]
        if (not isinstance(branch, dict) or branch.get('applied') is not applied
                or branch.get('intent') != task['click']):
            raise ValueError('Wrong execution outcome')
        revised = _buttons(branch['output'], expected, presentation)
        if recovery:
            restored = _buttons(branch['restored'], expected, presentation)
            if (restored.spec != revised.spec
                    or (presentation is not None and restored.text != revised.text)):
                raise ValueError('Restored page differs')


def verify_ui_replay(replay, bundle, splits):
    """Recompute control semantics; capture provenance still requires independent review."""
    if (replay.get('format') != 'spora-native-ui-replay-v1'
            or replay.get('candidate_bundle_sha256') != bundle
            or not isinstance(replay.get('case_digests'), dict)
            or not isinstance(replay.get('results'), dict)):
        raise ValueError('Invalid UI capture')
    rows = replay['results']
    counts = {'text': 0, 'paired': 0, 'recovery': 0}
    for name in ('heldout_new', 'recovery'):
        split = splits[name]
        raw = Path(split['artifact']['path']).read_bytes()
        manifest = json.loads(raw)
        if (sha256(raw).hexdigest() != split['artifact']['sha256']
                or manifest['sealed'] is not True
                or replay['case_digests'][name] != split['case_digest']):
            raise ValueError('Unbound UI split')
        for case in manifest['cases']:
            if 'native_ui' not in case['payload']:
                continue
            task = case['payload']['native_ui']
            row = rows[case['case_id']]
            if (not isinstance(row, dict) or row.get('source') != 'model'
                    or row.get('host_completed') is not False):
                raise ValueError('Not a native response')
            if task == 'text' and name == 'heldout_new':
                if _response(row['initial']).spec is not None:
                    raise ValueError('Expected plain text')
                counts['text'] += 1
            elif isinstance(task, dict):
                _pair(task, row, name == 'recovery')
                counts['recovery' if name == 'recovery' else 'paired'] += 1
            else:
                raise ValueError('Invalid UI task')
    if not all(counts.values()) or sum(counts.values()) != len(rows):
        raise ValueError('Incomplete UI coverage')
    return counts
