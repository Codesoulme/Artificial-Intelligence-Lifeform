"""Terminal and Markdown adapters for validated SPORA UI trees."""

from dataclasses import dataclass
import re
import unicodedata

from .generative_ui_protocol import GenerativeUISpec, UINode, ensure_valid_ui_spec


MARKDOWN_ESCAPE = frozenset('\\`*_[]()<>#!|~+-')


def sanitize_terminal_text(value):
    return ''.join(
        character
        for character in str(value)
        if character in '\n\t'
        or (
            ord(character) >= 32
            and unicodedata.category(character)[0] != 'C'
        )
    )


def _safe_text(value):
    return sanitize_terminal_text(value)


def _markdown_text(value):
    escaped = []
    for character in _safe_text(value):
        if character in MARKDOWN_ESCAPE:
            escaped.append('\\')
        escaped.append(character)
    return ''.join(escaped)


def _cell(value):
    return (
        _markdown_text(value)
        .replace('\n', '<br>')
    )


def _render_node(node: UINode):
    props = node.props
    if node.type == 'text':
        return _markdown_text(props['text'])
    if node.type == 'heading':
        return f"{'#' * props['level']} {_markdown_text(props['text'])}"
    if node.type == 'list':
        marker = (
            (lambda index: f'{index}.')
            if props['ordered']
            else (lambda index: '-')
        )
        return '\n'.join(
            f'{marker(index)} {_markdown_text(item)}'
            for index, item in enumerate(props['items'], 1)
        )
    if node.type == 'table':
        header = '| ' + ' | '.join(_cell(column) for column in props['columns']) + ' |'
        divider = '| ' + ' | '.join('---' for _ in props['columns']) + ' |'
        rows = [
            '| ' + ' | '.join(_cell(cell) for cell in row) + ' |'
            for row in props['rows']
        ]
        return '\n'.join((header, divider, *rows))
    if node.type == 'progress':
        maximum = props['max']
        ratio = min(1., max(0., float(props['value']) / float(maximum)))
        width = 20
        filled = round(width * ratio)
        bar = '#' * filled + '-' * (width - filled)
        label = _markdown_text(props.get('label', '')).strip()
        percent = round(ratio * 100)
        prefix = f'{label} ' if label else ''
        return f'{prefix}[{bar}] {percent}%'
    if node.type == 'input':
        placeholder = _markdown_text(props.get('placeholder', ''))
        value = _markdown_text(props.get('value', ''))
        shown = value or placeholder
        suffix = f' {shown}' if shown else ''
        return f"{_markdown_text(props['label'])}: [{suffix.strip()}]"
    if node.type == 'select':
        value = _markdown_text(props.get('value', ''))
        selected = next(
            (
                _markdown_text(option['label'])
                for option in props['options']
                if option['value'] == value
            ),
            value,
        )
        options = ' | '.join(
            _markdown_text(option['label'])
            for option in props['options']
        )
        return f"{_markdown_text(props['label'])}: [{selected}] ({options})"
    if node.type == 'confirm':
        confirm_label = _markdown_text(props.get('confirm_label', '确认'))
        cancel_label = _markdown_text(props.get('cancel_label', '取消'))
        return f"{_markdown_text(props['prompt'])} [{confirm_label}] [{cancel_label}]"
    if node.type == 'code':
        language = _safe_text(props.get('language', '')).strip().replace('`', '')
        code = _safe_text(props['code'])
        longest = max(
            (len(run) for run in re.findall(r'`+', code)),
            default=0,
        )
        fence = '`' * max(3, longest + 1)
        return f'{fence}{language}\n{code}\n{fence}'
    if node.type == 'button':
        return f"[{_markdown_text(props['label'])}]"
    if node.type == 'divider':
        return '---'
    if node.type == 'card':
        parts = []
        if props.get('title'):
            parts.append(f"### {_markdown_text(props['title'])}")
        parts.extend(_render_node(child) for child in node.children)
        return '\n\n'.join(part for part in parts if part)
    if node.type in {'col', 'row'}:
        separator = '\n\n' if node.type == 'col' else '\n'
        return separator.join(
            part for part in (_render_node(child) for child in node.children) if part
        )
    raise ValueError(f'No terminal renderer for component: {node.type}')


@dataclass(frozen=True)
class TerminalUIAdapter:
    name: str = 'terminal-markdown-v1'

    def render(self, spec: GenerativeUISpec):
        spec = ensure_valid_ui_spec(spec)
        parts = []
        if spec.title:
            parts.append(f'# {_markdown_text(spec.title)}')
        if spec.description:
            parts.append(_markdown_text(spec.description))
        body = _render_node(spec.root)
        if body:
            parts.append(body)
        return '\n\n'.join(parts).strip()


def render_terminal_ui(spec: GenerativeUISpec):
    return TerminalUIAdapter().render(spec)
