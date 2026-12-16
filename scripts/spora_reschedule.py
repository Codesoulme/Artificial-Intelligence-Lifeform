"""Read a synthetic UI ledger at an observation boundary; never schedule or dispatch."""
from dataclasses import asdict, dataclass

from scripts.audit_spora_ui_reference import reference
from scripts import spora_reviewed_reminders as reminders
from spora.generative_ui_session import GenerativeUISession
from spora.research_feedback_permission import fingerprint
from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_receipt_view import ReadReceipt
from spora.research_revision_state import RevisionState
from spora.research_ui_delivery import delivery_context, observe


def clock(minute):
    if type(minute) is not int or not 0 <= minute < 1440:
        raise ValueError('Expected a minute of day')
    return f'{minute//60:02d}:{minute%60:02d}'


@dataclass(frozen=True)
class Appointment:
    name: str
    initial: int
    requested: int

    def __post_init__(self):
        if not self.name.strip() or clock(self.initial) == clock(self.requested):
            raise ValueError('Expected a named reschedule')

    @property
    def root(self):
        return 'move-' + fingerprint(asdict(self))

    def spec(self):
        buttons = [f'{self.name}改到{clock(self.requested)}', f'保留{clock(self.initial)}']
        return reference(buttons, buttons[0])


@dataclass(frozen=True)
class Schedule:
    appointment: Appointment
    action: str
    outcome: str | None
    applied: bool | None
    start: reminders.Reading

def candidate(path, appointment, service, heads, *, expected=None):
    # A historical schedule never grants permission to reuse an old preference.
    current = capture(path)
    schedule = read(snapshot(path, current), appointment)
    # Keep cooperating preference writers out through the final UI comparison.
    # The UI ledger is separate; this is still only a point-in-time reading.
    with service.snapshot(heads) as state:
        lead = reminders.project(state)['lead']
        result = reminders.reminder(schedule.start, lead)
        if current != capture(path) or (expected is not None and expected != reminders.handle(result)):
            raise ValueError('Stale schedule or permission')
        return result


def store(path=None):
    return LearnedRevisionState(RevisionState(), None, None, None, state_path=path,
                                head_sha256=fingerprint('synthetic-reschedule-v1'))


def request(path, appointment):
    ui = GenerativeUISession(store(path))
    ui.begin(appointment.name, appointment.spec(), ui_instance_id=appointment.root)
    ui.render('terminal')
    event = ui.apply_action('control', 'change', ui_instance_id=appointment.root,
                            action_request_id='move', requires_outcome=True)
    observe(ui, event['event_id'], 'accepted')
    return event['event_id']


def capture(path):
    state = store(path).state
    summary = state.verify_event_ledger()
    return ReadReceipt(summary['events'], summary['head_hash'])


def snapshot(path, receipt):
    # Flatten the verified prefix only. Do not copy current UI or association fields.
    events = store(path).state.all_ledger_events()[:receipt.count]
    if len(events) != receipt.count or not events or events[-1]['event_hash'] != receipt.ledger_head_hash:
        raise ValueError('Missing or divergent UI receipt')
    view = store()
    view.state.restore_ledger(dict(view.state.ledger_snapshot(), ledger_events=events,
                                  ledger_event_count=len(events), ledger_head_hash=receipt.ledger_head_hash))
    view.state.verify_event_ledger()
    return view


def read(view, appointment):
    ui = GenerativeUISession.restore(view, appointment.root)
    current = ui.current
    if current.state_version != 0 or current.spec.to_json() != appointment.spec().to_json():
        raise ValueError('Unexpected reschedule control')
    action = current.pending_action_event_id
    context = delivery_context(ui, action)
    if not context['accepted_seen']:
        raise ValueError('No acceptance observed')
    terminal = context['outcome']
    applied = terminal['applied'] if terminal else None
    start = appointment.requested if applied else appointment.initial
    if terminal and terminal['state_code'] != f'minute-{start}':
        raise ValueError('Reported time conflicts with the bound action')
    basis = [(appointment.root, current.generated_event_id, 'initial')]
    if terminal:
        basis.append((current.outcome_event_id, action, 'outcome'))
    return Schedule(appointment, action, current.outcome_event_id, applied,
                    reminders.Reading(start, tuple(basis)))


def evidence(schedule, *, full):
    plan = schedule.appointment
    lines = []
    if full or not schedule.applied:
        lines.append(f'{plan.name}原定{clock(plan.initial)}开始。')
    if full or schedule.applied:
        lines.append(f'{plan.name}改到{clock(plan.requested)}的申请已受理。')
    if schedule.applied is not None:
        outcome = '执行成功' if schedule.applied else '被拒绝'
        lines.append(f'{plan.name}的改期申请{outcome}。')
    return lines
