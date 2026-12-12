"""Validated declarative UI trees for model-generated presentations."""

from dataclasses import dataclass, field
import json
import math
import re
import unicodedata
from typing import Any


FORMAT = 'spora-generative-ui-v1'
MAX_SPEC_BYTES = 65_536
MAX_NODES = 128
MAX_DEPTH = 16
MAX_TEXT_CHARS = 4_000
MAX_ACTION_PAYLOAD_CHARS = 2_000

ACTION_KINDS = frozenset({'submit', 'select', 'confirm', 'cancel'})
DANGEROUS_KEYS = frozenset({
    'command',
    'dangerouslysetinnerhtml',
    'href',
    'html',
    'javascript',
    'script',
    'shell',
    'srcdoc',
    'style',
    'url',
})
ID_PATTERN = re.compile(r'^[A-Za-z0-9_.:-]{1,64}$')
STATE_BINDING_PATTERN = re.compile(r'^\$?[A-Za-z_][A-Za-z0-9_.-]{0,127}$')
UI_BLOCK_PATTERN = re.compile(
    r'```(?P<label>spora-ui|json)[ \t]*\n(?P<body>.*?)```',
    re.DOTALL | re.IGNORECASE,
)
UNSAFE_ACTION_URI = re.compile(
    r'^\s*(?:data|file|ftp|https?|javascript|vbscript):',
    re.IGNORECASE,
)


class GenerativeUIError(ValueError):
    """Raised when a proposed UI tree violates the host contract."""


@dataclass(frozen=True)
class ComponentDefinition:
    name: str
    required_props: tuple[str, ...] = ()
    optional_props: tuple[str, ...] = ()
    container: bool = False
    action_kinds: tuple[str, ...] = ()

    @property
    def allowed_props(self):
        return frozenset((*self.required_props, *self.optional_props))

    def descriptor(self):
        return {
            'name': self.name,
            'required': list(self.required_props),
            'optional': list(self.optional_props),
            'container': self.container,
            'actions': list(self.action_kinds),
        }


@dataclass(frozen=True)
class ComponentCatalog:
    components: tuple[ComponentDefinition, ...]

    def __post_init__(self):
        names = [component.name for component in self.components]
        if len(names) != len(set(names)):
            raise ValueError('UI component names must be unique')
        object.__setattr__(
            self,
            '_by_name',
            {component.name: component for component in self.components},
        )

    def get(self, name):
        return self._by_name.get(name)

    def as_dict(self):
        return {
            'format': FORMAT,
            'components': [
                component.descriptor() for component in self.components
            ],
        }


TERMINAL_CATALOG = ComponentCatalog((
    ComponentDefinition('text', ('text',), ('tone',)),
    ComponentDefinition('heading', ('text',), ('level',)),
    ComponentDefinition('list', ('items',), ('ordered',)),
    ComponentDefinition('table', ('columns', 'rows')),
    ComponentDefinition('progress', ('value',), ('label', 'max')),
    ComponentDefinition(
        'input',
        ('label',),
        ('value', 'placeholder', 'input_type'),
        action_kinds=('select', 'submit'),
    ),
    ComponentDefinition(
        'select',
        ('label', 'options'),
        ('value',),
        action_kinds=('select', 'submit'),
    ),
    ComponentDefinition(
        'confirm',
        ('prompt',),
        ('confirm_label', 'cancel_label'),
        action_kinds=('confirm', 'cancel'),
    ),
    ComponentDefinition('code', ('code',), ('language',)),
    ComponentDefinition('button', ('label',), ('variant',), action_kinds=ACTION_KINDS),
    ComponentDefinition('divider'),
    ComponentDefinition('col', (), ('gap',), container=True),
    ComponentDefinition('row', (), ('gap',), container=True),
    ComponentDefinition('card', (), ('title',), container=True),
))


@dataclass(frozen=True)
class UIAction:
    id: str
    kind: str
    label: str
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self):
        return {
            'id': self.id,
            'kind': self.kind,
            'label': self.label,
            'payload': copy_json(self.payload),
        }


@dataclass(frozen=True)
class UINode:
    id: str
    type: str
    props: dict[str, Any] = field(default_factory=dict)
    children: tuple['UINode', ...] = ()
    actions: tuple[UIAction, ...] = ()
    accessibility: dict[str, str] = field(default_factory=dict)
    state_bindings: dict[str, str] = field(default_factory=dict)

    def as_dict(self):
        result = {
            'id': self.id,
            'type': self.type,
            'props': copy_json(self.props),
        }
        if self.children:
            result['children'] = [child.as_dict() for child in self.children]
        if self.actions:
            result['actions'] = [action.as_dict() for action in self.actions]
        if self.accessibility:
            result['accessibility'] = dict(self.accessibility)
        if self.state_bindings:
            result['state_bindings'] = dict(self.state_bindings)
        return result


@dataclass(frozen=True)
class GenerativeUISpec:
    root: UINode
    title: str | None = None
    description: str | None = None
    accessibility: dict[str, str] = field(default_factory=dict)

    def as_dict(self):
        result = {
            'format': FORMAT,
            'root': self.root.as_dict(),
        }
        if self.title is not None:
            result['title'] = self.title
        if self.description is not None:
            result['description'] = self.description
        if self.accessibility:
            result['accessibility'] = dict(self.accessibility)
        return result

    def to_json(self):
        return json.dumps(
            self.as_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )

    def node_count(self):
        def count(node):
            return 1 + sum(count(child) for child in node.children)

        return count(self.root)


@dataclass(frozen=True)
class UIResponseParts:
    text: str
    spec: GenerativeUISpec | None
    error: str | None = None


def copy_json(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _require_mapping(value, path):
    if not isinstance(value, dict):
        raise GenerativeUIError(f'{path} must be an object')
    return value


def _require_string(value, path, *, maximum=MAX_TEXT_CHARS, allow_empty=True):
    if not isinstance(value, str):
        raise GenerativeUIError(f'{path} must be a string')
    if not allow_empty and not value.strip():
        raise GenerativeUIError(f'{path} must not be empty')
    if len(value) > maximum:
        raise GenerativeUIError(f'{path} exceeds {maximum} characters')
    return value


def _reject_dangerous_keys(value, path='$', active=None, *, depth=0):
    if depth > MAX_DEPTH + 4:
        raise GenerativeUIError('UI value is nested too deeply')
    active = set() if active is None else active
    if isinstance(value, (dict, list)):
        object_id = id(value)
        if object_id in active:
            raise GenerativeUIError('UI value contains a cycle')
        active.add(object_id)
        try:
            if isinstance(value, dict):
                for key, child in value.items():
                    if not isinstance(key, str):
                        raise GenerativeUIError(f'{path} contains a non-string key')
                    if key.lower() in DANGEROUS_KEYS:
                        raise GenerativeUIError(f'{path}.{key} is not permitted')
                    _reject_dangerous_keys(
                        child,
                        f'{path}.{key}',
                        active,
                        depth=depth + 1,
                    )
            else:
                for index, child in enumerate(value):
                    _reject_dangerous_keys(
                        child,
                        f'{path}[{index}]',
                        active,
                        depth=depth + 1,
                    )
        finally:
            active.remove(object_id)


def _validate_identifier(value, path):
    value = _require_string(value, path, maximum=64, allow_empty=False)
    if ID_PATTERN.fullmatch(value) is None:
        raise GenerativeUIError(f'{path} contains unsupported characters')
    return value


def _validate_action_data(value, path='$', *, depth=0):
    if depth > 6:
        raise GenerativeUIError(f'{path} is nested too deeply')
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise GenerativeUIError(f'{path} must be finite')
        return value
    if isinstance(value, str):
        value = _require_string(value, path, maximum=1_000)
        if any(
            character not in '\n\t'
            and unicodedata.category(character)[0] == 'C'
            for character in value
        ):
            raise GenerativeUIError(f'{path} contains control characters')
        if UNSAFE_ACTION_URI.match(value):
            raise GenerativeUIError(f'{path} contains an unsupported URI')
        return value
    if isinstance(value, list):
        if len(value) > 32:
            raise GenerativeUIError(f'{path} exceeds 32 entries')
        return [
            _validate_action_data(item, f'{path}[{index}]', depth=depth + 1)
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        if len(value) > 32:
            raise GenerativeUIError(f'{path} exceeds 32 fields')
        _reject_dangerous_keys(value, path)
        return {
            _require_string(
                key,
                f'{path}.key',
                maximum=80,
                allow_empty=False,
            ): _validate_action_data(
                item,
                f'{path}.{key}',
                depth=depth + 1,
            )
            for key, item in value.items()
        }
    raise GenerativeUIError(f'{path} contains an unsupported value type')


def validate_action_input(value):
    """Validate host-supplied UI form/action data without executable fields."""
    return _validate_action_data(value, '$.user_input')


def _declared_action_values(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _declared_action_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _declared_action_values(child)
    else:
        yield value


def _action_input_matches(declared, supplied):
    if isinstance(declared, dict):
        return (
            isinstance(supplied, dict)
            and set(supplied) <= set(declared)
            and all(
                _action_input_matches(declared[key], value)
                for key, value in supplied.items()
            )
        )
    if isinstance(declared, list):
        return (
            isinstance(supplied, list)
            and len(supplied) == len(declared)
            and all(
                _action_input_matches(expected, value)
                for expected, value in zip(declared, supplied, strict=True)
            )
        )
    return declared == supplied


def validate_action_interaction(action, user_input):
    """Require runtime action data to stay inside the declared payload."""
    user_input = validate_action_input(user_input)
    if user_input is None:
        return None
    if action.kind in {'confirm', 'cancel'} and type(user_input) is bool:
        return user_input
    if _action_input_matches(action.payload, user_input):
        return user_input
    if not isinstance(user_input, (dict, list)) and any(
        _action_input_matches(value, user_input)
        for value in _declared_action_values(action.payload)
    ):
        return user_input
    raise GenerativeUIError('UI action input is not allowed by the declared action')


def _validate_string_list(value, path, *, maximum_items, maximum_chars):
    if not isinstance(value, list) or not value:
        raise GenerativeUIError(f'{path} must be a non-empty array')
    if len(value) > maximum_items:
        raise GenerativeUIError(f'{path} exceeds {maximum_items} items')
    return [
        _require_string(item, f'{path}[{index}]', maximum=maximum_chars, allow_empty=False)
        for index, item in enumerate(value)
    ]


def _validate_props(node_type, props, path):
    if node_type == 'text':
        result = {'text': _require_string(props['text'], f'{path}.text')}
        if 'tone' in props:
            tone = props['tone']
            if tone not in {'plain', 'muted', 'success', 'warning'}:
                raise GenerativeUIError(f'{path}.tone is unsupported')
            result['tone'] = tone
        return result
    if node_type == 'heading':
        result = {'text': _require_string(props['text'], f'{path}.text')}
        level = props.get('level', 1)
        if type(level) is not int or level not in {1, 2, 3}:
            raise GenerativeUIError(f'{path}.level must be 1, 2, or 3')
        result['level'] = level
        return result
    if node_type == 'list':
        result = {
            'items': _validate_string_list(
                props['items'],
                f'{path}.items',
                maximum_items=64,
                maximum_chars=1_000,
            )
        }
        ordered = props.get('ordered', False)
        if type(ordered) is not bool:
            raise GenerativeUIError(f'{path}.ordered must be boolean')
        result['ordered'] = ordered
        return result
    if node_type == 'table':
        columns = _validate_string_list(
            props['columns'],
            f'{path}.columns',
            maximum_items=12,
            maximum_chars=200,
        )
        rows = props['rows']
        if not isinstance(rows, list) or len(rows) > 100:
            raise GenerativeUIError(f'{path}.rows must be an array of at most 100 rows')
        clean_rows = []
        for row_index, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != len(columns):
                raise GenerativeUIError(
                    f'{path}.rows[{row_index}] must match the column count'
                )
            clean_rows.append([
                _require_string(
                    cell,
                    f'{path}.rows[{row_index}][{column_index}]',
                    maximum=500,
                )
                for column_index, cell in enumerate(row)
            ])
        return {'columns': columns, 'rows': clean_rows}
    if node_type == 'progress':
        value = props['value']
        maximum = props.get('max', 100)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise GenerativeUIError(f'{path}.value must be a finite number')
        if (
            isinstance(maximum, bool)
            or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum)
            or maximum <= 0
            or value < 0
            or value > maximum
        ):
            raise GenerativeUIError(f'{path}.value must be between zero and max')
        result = {'value': value, 'max': maximum}
        if 'label' in props:
            result['label'] = _require_string(props['label'], f'{path}.label')
        return result
    if node_type == 'input':
        result = {'label': _require_string(props['label'], f'{path}.label')}
        for key in ('value', 'placeholder'):
            if key in props:
                result[key] = _require_string(props[key], f'{path}.{key}', maximum=1_000)
        input_type = props.get('input_type', 'text')
        if input_type not in {'text', 'number', 'date'}:
            raise GenerativeUIError(f'{path}.input_type is unsupported')
        result['input_type'] = input_type
        return result
    if node_type == 'select':
        result = {'label': _require_string(props['label'], f'{path}.label')}
        options = props['options']
        if not isinstance(options, list) or not 1 <= len(options) <= 50:
            raise GenerativeUIError(f'{path}.options must contain 1 to 50 entries')
        clean_options = []
        for index, option in enumerate(options):
            option = _require_mapping(option, f'{path}.options[{index}]')
            if set(option) != {'label', 'value'}:
                raise GenerativeUIError(
                    f'{path}.options[{index}] must contain label and value'
                )
            clean_options.append({
                'label': _require_string(option['label'], f'{path}.options[{index}].label', maximum=200),
                'value': _require_string(option['value'], f'{path}.options[{index}].value', maximum=200),
            })
        result['options'] = clean_options
        if 'value' in props:
            result['value'] = _require_string(props['value'], f'{path}.value', maximum=200)
        return result
    if node_type == 'confirm':
        result = {'prompt': _require_string(props['prompt'], f'{path}.prompt')}
        for key in ('confirm_label', 'cancel_label'):
            if key in props:
                result[key] = _require_string(props[key], f'{path}.{key}', maximum=80)
        return result
    if node_type == 'code':
        result = {
            'code': _require_string(props['code'], f'{path}.code', maximum=8_000),
            'language': _require_string(
                props.get('language', ''),
                f'{path}.language',
                maximum=40,
            ),
        }
        return result
    if node_type == 'button':
        result = {'label': _require_string(props['label'], f'{path}.label', maximum=80)}
        variant = props.get('variant', 'secondary')
        if variant not in {'primary', 'secondary', 'danger'}:
            raise GenerativeUIError(f'{path}.variant is unsupported')
        result['variant'] = variant
        return result
    if node_type == 'divider':
        return {}
    if node_type == 'col' or node_type == 'row':
        gap = props.get('gap', 1)
        if type(gap) is not int or not 0 <= gap <= 8:
            raise GenerativeUIError(f'{path}.gap must be an integer from 0 to 8')
        return {'gap': gap}
    if node_type == 'card':
        result = {}
        if 'title' in props:
            result['title'] = _require_string(props['title'], f'{path}.title', maximum=200)
        return result
    raise GenerativeUIError(f'{path}.type is unsupported')


def _parse_accessibility(value, path):
    value = _require_mapping(value, path)
    unknown = set(value) - {'label', 'description'}
    if unknown:
        raise GenerativeUIError(f'{path} contains unsupported fields')
    return {
        key: _require_string(item, f'{path}.{key}', maximum=500)
        for key, item in value.items()
    }


def _parse_state_bindings(value, path):
    value = _require_mapping(value, path)
    if len(value) > 16:
        raise GenerativeUIError(f'{path} exceeds 16 bindings')
    result = {}
    for key, item in value.items():
        key = _require_string(key, f'{path}.key', maximum=80, allow_empty=False)
        item = _require_string(item, f'{path}.{key}', maximum=160, allow_empty=False)
        if STATE_BINDING_PATTERN.fullmatch(item) is None:
            raise GenerativeUIError(f'{path}.{key} is not a supported state binding')
        result[key] = item
    return result


def _parse_action(value, path, definition, action_ids):
    value = _require_mapping(value, path)
    unknown = set(value) - {'id', 'kind', 'label', 'payload'}
    if unknown:
        raise GenerativeUIError(f'{path} contains unsupported fields')
    action_id = _validate_identifier(value.get('id'), f'{path}.id')
    if action_id in action_ids:
        raise GenerativeUIError(f'Duplicate action id: {action_id}')
    action_ids.add(action_id)
    kind = value.get('kind')
    if kind not in ACTION_KINDS or kind not in definition.action_kinds:
        raise GenerativeUIError(f'{path}.kind is not allowed for {definition.name}')
    label = _require_string(
        value.get('label'),
        f'{path}.label',
        maximum=80,
        allow_empty=False,
    )
    payload = _require_mapping(value.get('payload', {}), f'{path}.payload')
    _reject_dangerous_keys(payload, f'{path}.payload')
    try:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise GenerativeUIError(f'{path}.payload must be JSON-safe') from error
    if len(encoded) > MAX_ACTION_PAYLOAD_CHARS:
        raise GenerativeUIError(f'{path}.payload is too large')
    payload = _validate_action_data(payload, f'{path}.payload')
    return UIAction(id=action_id, kind=kind, label=label, payload=copy_json(payload))


@dataclass
class _NodeValidationState:
    catalog: ComponentCatalog
    node_count: int = 0
    node_ids: set[str] = field(default_factory=set)
    action_ids: set[str] = field(default_factory=set)
    active_objects: set[int] = field(default_factory=set)


def _parse_node(value, path, *, depth, state):
    if depth > MAX_DEPTH:
        raise GenerativeUIError(f'UI depth exceeds {MAX_DEPTH}')
    value = _require_mapping(value, path)
    object_id = id(value)
    if object_id in state.active_objects:
        raise GenerativeUIError('UI tree contains a cycle')
    state.active_objects.add(object_id)
    try:
        state.node_count += 1
        if state.node_count > MAX_NODES:
            raise GenerativeUIError(f'UI tree exceeds {MAX_NODES} nodes')
        unknown = set(value) - {
            'id',
            'type',
            'props',
            'children',
            'actions',
            'accessibility',
            'state_bindings',
        }
        if unknown:
            raise GenerativeUIError(f'{path} contains unsupported fields')
        node_id = _validate_identifier(value.get('id'), f'{path}.id')
        if node_id in state.node_ids:
            raise GenerativeUIError(f'Duplicate node id: {node_id}')
        state.node_ids.add(node_id)
        node_type = _require_string(
            value.get('type'),
            f'{path}.type',
            maximum=40,
            allow_empty=False,
        )
        definition = state.catalog.get(node_type)
        if definition is None:
            raise GenerativeUIError(f'Unknown UI component: {node_type}')
        props = _require_mapping(value.get('props', {}), f'{path}.props')
        if set(props) - definition.allowed_props:
            raise GenerativeUIError(f'{path}.props contains unsupported fields')
        missing_props = set(definition.required_props) - set(props)
        if missing_props:
            raise GenerativeUIError(
                f'{path}.props is missing required fields: '
                f'{sorted(missing_props)}'
            )
        _reject_dangerous_keys(props, f'{path}.props')
        clean_props = _validate_props(node_type, props, f'{path}.props')

        raw_children = value.get('children', [])
        if not isinstance(raw_children, list):
            raise GenerativeUIError(f'{path}.children must be an array')
        if not definition.container and raw_children:
            raise GenerativeUIError(f'{node_type} cannot contain children')
        if definition.container and not raw_children:
            raise GenerativeUIError(f'{node_type} requires at least one child')
        children = tuple(
            _parse_node(
                child,
                f'{path}.children[{index}]',
                depth=depth + 1,
                state=state,
            )
            for index, child in enumerate(raw_children)
        )

        raw_actions = value.get('actions', [])
        if not isinstance(raw_actions, list):
            raise GenerativeUIError(f'{path}.actions must be an array')
        if raw_actions and not definition.action_kinds:
            raise GenerativeUIError(f'{node_type} cannot declare actions')
        actions = tuple(
            _parse_action(
                action,
                f'{path}.actions[{index}]',
                definition,
                state.action_ids,
            )
            for index, action in enumerate(raw_actions)
        )
        accessibility = _parse_accessibility(
            value.get('accessibility', {}),
            f'{path}.accessibility',
        )
        state_bindings = _parse_state_bindings(
            value.get('state_bindings', {}),
            f'{path}.state_bindings',
        )
        return UINode(
            id=node_id,
            type=node_type,
            props=clean_props,
            children=children,
            actions=actions,
            accessibility=accessibility,
            state_bindings=state_bindings,
        )
    finally:
        state.active_objects.remove(object_id)


def parse_generative_ui(value, *, catalog=TERMINAL_CATALOG):
    """Parse a JSON-compatible tree and return a validated immutable spec."""
    value = _require_mapping(value, '$')
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    except RecursionError as error:
        raise GenerativeUIError('UI spec is nested too deeply') from error
    except (TypeError, ValueError) as error:
        raise GenerativeUIError('UI spec must contain JSON-safe values') from error
    if len(encoded) > MAX_SPEC_BYTES:
        raise GenerativeUIError(f'UI spec exceeds {MAX_SPEC_BYTES} bytes')
    _reject_dangerous_keys(value)
    unknown = set(value) - {'format', 'root', 'title', 'description', 'accessibility'}
    if unknown:
        raise GenerativeUIError('UI spec contains unsupported fields')
    if value.get('format') != FORMAT:
        raise GenerativeUIError(f'UI spec format must be {FORMAT}')
    if 'root' not in value:
        raise GenerativeUIError('UI spec root is required')
    title = None
    description = None
    if 'title' in value:
        title = _require_string(value['title'], '$.title', maximum=200)
    if 'description' in value:
        description = _require_string(value['description'], '$.description', maximum=1_000)
    accessibility = _parse_accessibility(
        value.get('accessibility', {}),
        '$.accessibility',
    )
    root = _parse_node(
        value['root'],
        '$.root',
        depth=0,
        state=_NodeValidationState(catalog=catalog),
    )
    return GenerativeUISpec(
        root=root,
        title=title,
        description=description,
        accessibility=accessibility,
    )


def ensure_valid_ui_spec(value):
    """Revalidate a spec at a trust boundary, including mutated dataclass fields."""
    if isinstance(value, GenerativeUISpec):
        value = value.as_dict()
    elif hasattr(value, 'as_dict'):
        value = value.as_dict()
    return parse_generative_ui(value)


def parse_generative_ui_json(text, *, catalog=TERMINAL_CATALOG):
    if not isinstance(text, str):
        raise GenerativeUIError('UI source must be text')
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as error:
        raise GenerativeUIError('UI source is not valid JSON') from error
    return parse_generative_ui(payload, catalog=catalog)


def extract_generative_ui(text, *, catalog=TERMINAL_CATALOG):
    """Extract one fenced UI proposal while preserving surrounding prose."""
    if not isinstance(text, str):
        return UIResponseParts(text=str(text), spec=None)
    for match in UI_BLOCK_PATTERN.finditer(text):
        label = match.group('label').lower()
        if len(match.group('body').encode('utf-8')) > MAX_SPEC_BYTES:
            return UIResponseParts(
                text=text,
                spec=None,
                error=f'UI block exceeds {MAX_SPEC_BYTES} bytes',
            )
        try:
            payload = json.loads(match.group('body'))
        except (json.JSONDecodeError, RecursionError):
            if label == 'spora-ui':
                return UIResponseParts(
                    text=text,
                    spec=None,
                    error='UI source is not valid JSON',
                )
            continue
        if not isinstance(payload, dict) or payload.get('format') != FORMAT:
            if label == 'spora-ui':
                return UIResponseParts(
                    text=text,
                    spec=None,
                    error=f'UI spec format must be {FORMAT}',
                )
            continue
        try:
            spec = parse_generative_ui(payload, catalog=catalog)
        except GenerativeUIError as error:
            return UIResponseParts(text=text, spec=None, error=str(error))
        remaining = (text[:match.start()] + text[match.end():]).strip()
        return UIResponseParts(text=remaining, spec=spec)
    return UIResponseParts(text=text, spec=None)


def ui_model_instructions(*, catalog=TERMINAL_CATALOG):
    """Return the runtime contract used when UI generation is enabled."""
    catalog_json = json.dumps(
        catalog.as_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return (
        'When a structured presentation materially helps, append exactly one '
        'fenced block labelled spora-ui containing JSON that conforms to '
        f'{FORMAT}. Use only the registered components in this catalog:\n'
        f'{catalog_json}\n'
        'Every node needs a unique id and type. Layout components use children. '
        'Actions are declarative host actions only: submit, select, confirm, or '
        'cancel. Never emit HTML, JavaScript, CSS, URLs, shell commands, or '
        'unregistered components. Use plain text when a UI does not improve the '
        'answer. The host validates and may fall back to text.'
    )


def presentation_for_verified_task(task, status, answer):
    """Build a conservative terminal presentation for structured tool results."""
    if status != 'verified' or not isinstance(answer, str):
        return None
    if task == 'planning':
        items = []
        for line in answer.splitlines():
            match = re.match(r'^\s*(?:\d+[.)、]|[-*])\s*(.+?)\s*$', line)
            if match is not None:
                items.append(match.group(1))
        if len(items) < 2:
            return None
        title = '执行计划'
        root = {
            'id': 'plan-root',
            'type': 'col',
            'props': {'gap': 1},
            'children': [
                {
                    'id': 'plan-title',
                    'type': 'heading',
                    'props': {'text': title, 'level': 2},
                },
                {
                    'id': 'plan-list',
                    'type': 'list',
                    'props': {'items': items, 'ordered': True},
                },
            ],
        }
        return parse_generative_ui({'format': FORMAT, 'root': root})
    if task == 'ordering':
        body = answer.strip().rstrip('。.!！')
        items = [item.strip() for item in re.split(r'[、,，>＞]', body) if item.strip()]
        if not 2 <= len(items) <= 32 or any(len(item) > 80 for item in items):
            return None
        root = {
            'id': 'order-root',
            'type': 'list',
            'props': {'items': items, 'ordered': True},
        }
        return parse_generative_ui({'format': FORMAT, 'root': root})
    return None


def find_declared_action(spec, node_id, action_id):
    """Return a validated action only when the spec declared it on that node."""
    spec = ensure_valid_ui_spec(spec)
    stack = [spec.root]
    while stack:
        node = stack.pop()
        if node.id == node_id:
            action = next(
                (candidate for candidate in node.actions if candidate.id == action_id),
                None,
            )
            if action is None:
                raise GenerativeUIError('UI action is not declared on the node')
            return action
        stack.extend(reversed(node.children))
    raise GenerativeUIError('UI action node is not present in the spec')
