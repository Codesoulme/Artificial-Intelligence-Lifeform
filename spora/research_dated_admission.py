"""Read admitted bindings by separately recorded effective and observation dates."""

from datetime import date

from .calendar_history import ObservationCalendar
from .research_version_timeline import VersionQuery, select_version


class DatedAdmissions:
    """A read-only projection of a verified trace, not a second writer."""

    def __init__(self, trace, dates):
        events = trace.ledger.ledger_events
        trace.ledger.verify_event_ledger()
        self._dates = {}
        observed = ObservationCalendar(())
        for event, row in zip(events, dates, strict=True):
            if (row['event'] != event['event_id'] or row['hash'] != event['event_hash']
                    or row['event'] in self._dates):
                raise ValueError('Calendar does not match the supplied history')
            effective, learned = date.fromisoformat(row['effective']), date.fromisoformat(row['observed'])
            observed = observed.append(learned)
            self._dates[row['event']] = effective, learned
        self._history = {k: tuple(v) for k, v in trace.history.items()}
        self.last_observation = observed.days[-1] if observed.days else None

    def read(self, entity, field, *, as_of, known_by, today):
        if any(type(day) is not date for day in (as_of, known_by, today)):
            raise ValueError('Explicit calendar dates required')
        history = self._history.get((entity, field), ())
        versions = [self._dates[v.event] for v in history]
        index = select_version(versions, VersionQuery('as_of', as_of, known_by), today)
        return history[index] if index is not None else None
