"""Experimental chronological selection over neural provenance; not a safety gate."""
from spora.internal_memory import read_provenance_batch


def select_event(model, state, key, order, as_of=None, max_scan=4096, batch_size=16, *, known_by=None):
    """Find an observation or effective-time candidate.

    ``as_of`` bounds effective time. ``known_by`` independently bounds which
    observations were available, inclusively. Later adjudications are not dated
    in this format, so past-knowledge queries cannot apply them retroactively.
    A neural unknown may hide an event;
    even a returned candidate cannot certify completeness or correctness.
    """
    if order not in ('first', 'latest', 'previous', 'effective_first', 'effective_latest', 'effective_previous'):
        raise ValueError('Unsupported event order')
    if state.internal is None or type(key) is not int or not 0 <= key < model.config.key_count:
        raise ValueError('Valid key and provenance required')
    if type(max_scan) is not int or max_scan < 1:
        raise ValueError('Positive scan budget required')
    effective = order.startswith('effective_')
    if effective and (type(as_of) is not int or as_of < 0):
        raise ValueError('Effective-time selection requires a nonnegative as-of time')
    if not effective and as_of is not None:
        raise ValueError('As-of time only applies to effective-time selection')
    if known_by is not None and (not effective or type(known_by) is not int or not 0 <= known_by < state.cursor):
        raise ValueError('Known-by time requires an observed event and effective-time selection')
    horizon = state.cursor if known_by is None else known_by + 1
    if state.internal.start_cursor != 0:
        return {'status': 'abstain', 'reason': 'incomplete_provenance_history'}
    if horizon > max_scan:
        return {'status': 'abstain', 'reason': 'scan_budget_exceeded'}
    resolutions = getattr(model, 'historical_resolutions', None) if known_by is None else None
    if resolutions is not None:
        from spora.historical_resolutions import HistoricalResolutions
        if not isinstance(resolutions, HistoricalResolutions):
            raise ValueError('Invalid historical resolutions')
        resolutions.validate(model, state)
    # Optional exact tensor metadata narrows the scan; the neural history still
    # supplies values/provenance and can remain uncertain. Legacy states scan
    # all events and are never silently backfilled with guessed keys.
    event_keys = getattr(state.internal, 'event_keys', None)
    if event_keys is None:
        if known_by is not None:
            return {'status': 'abstain', 'reason': 'complete_event_key_index_required'}
        events = list(range(horizon))
    else:
        state.internal.validate(model, state)
        indexed = __import__('torch').cat(event_keys)[:horizon]
        events = (indexed == key).nonzero(as_tuple=True)[0].tolist()
    rows = read_provenance_batch(model, state, [(key, event) for event in events], batch_size)
    if len(rows) != len(events):
        raise ValueError('Provenance batch did not cover all selected events')
    candidates = []
    effective_events = {}
    for event, row in zip(events, rows):
        if row.get('reason') == 'unknown_event':
            # With a complete event-key index this event is known to belong to
            # the requested key. An unreadable neural value cannot be treated
            # as absence without risking a false historical answer.
            if event_keys is not None:
                return {'status': 'abstain', 'reason': 'indexed_event_unreadable', 'event_time': event}
            continue
        if 'reason' in row:
            return {'status': 'abstain', 'reason': 'uncertain_provenance', 'event_time': event}
        # A deferred direct/report observation may describe an earlier fact
        # that changes the effective ordering. It is not safe to silently skip
        # it and return a confidently wrong earlier candidate. This deliberately
        # abstains until that observation is resolved; it does not accept it as
        # truth or guarantee that unknown neural reads reveal every event.
        if effective and row.get('action') == 'defer' and row.get('source') in ('direct', 'report'):
            valid_at = row.get('valid_at')
            if type(valid_at) is not int or valid_at < 0 or valid_at <= as_of:
                entry = None if resolutions is None else resolutions.verify(model, state, key, event, row)
                if entry is None:
                    return {'status': 'abstain', 'reason': 'unresolved_factual_observation', 'event_time': event}
                if entry['decision'] == 'confirm':
                    effective_events.setdefault(valid_at, []).append((event, entry['source']))
                continue
        if row.get('action') in ('new', 'correct'):
            candidates.append(event)
            if effective:
                valid_at = row.get('valid_at')
                if type(valid_at) is not int or valid_at < 0:
                    return {'status': 'abstain', 'reason': 'missing_effective_time', 'event_time': event}
                if valid_at <= as_of:
                    effective_events.setdefault(valid_at, []).append((event, row.get('source')))
    if effective:
        times = sorted(effective_events)
        index = {'effective_first': 0, 'effective_latest': -1, 'effective_previous': -2}[order]
        if len(times) < (2 if order == 'effective_previous' else 1):
            return {'status': 'abstain', 'reason': 'insufficient_effective_candidates'}
        effective_time = times[index]
        event_rows = effective_events[effective_time]
        # Observation order breaks ties within one source class only. Matching
        # neural predictions cannot establish that two observations agree.
        if len({source for _, source in event_rows}) > 1:
            return {
                'status': 'abstain',
                'reason': 'equal_effective_time_source_tie',
                'effective_time': effective_time,
                'events': [event for event, _ in event_rows],
                'sources': [source for _, source in event_rows],
            }
        return {'status': 'experimental_candidate', 'event_time': event_rows[-1][0],
                'effective_time': effective_time, 'candidate_count': len(times),
                'checked_events': len(events), 'history_events': horizon,
                'warning': 'neural_unknown_may_hide_events;effective_time_decoded_from_provenance'}
    index = {'first': 0, 'latest': -1, 'previous': -2}[order]
    if len(candidates) < (2 if order == 'previous' else 1):
        return {'status': 'abstain', 'reason': 'insufficient_observed_candidates'}
    return {'status': 'experimental_candidate', 'event_time': candidates[index],
            'candidate_count': len(candidates), 'checked_events': state.cursor,
            'warning': 'neural_unknown_may_hide_events;observation_order_only'}
