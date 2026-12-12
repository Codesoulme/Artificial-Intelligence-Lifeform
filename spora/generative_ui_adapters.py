"""Host-side adapter selection for validated generative UI trees."""

from dataclasses import dataclass

from .generative_ui_protocol import ensure_valid_ui_spec
from .generative_ui_terminal import TerminalUIAdapter


@dataclass(frozen=True)
class OpenUIHostPlan:
    """A validated tree ready for an OpenUI component-library host."""

    spec: dict
    adapter: str = 'openui-host-v1'
    executable_payload: bool = False

    def as_dict(self):
        return {
            'adapter': self.adapter,
            'executable_payload': self.executable_payload,
            'spec': self.spec,
        }


def prepare_openui_host(spec):
    spec = ensure_valid_ui_spec(spec)
    return OpenUIHostPlan(spec=spec.as_dict())


def render_for_surface(spec, surface):
    """Render locally when possible; platform hosts consume the validated tree."""
    if surface in {'terminal', 'cli', 'command_line'}:
        return TerminalUIAdapter().render(spec)
    if surface == 'openui':
        raise ValueError(
            'OpenUI rendering requires a host component library; '
            'send prepare_openui_host(spec) to that host'
        )
    raise ValueError(f'Unsupported UI surface: {surface}')
