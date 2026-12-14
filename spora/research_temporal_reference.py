"""Resolve a learned temporal relation into a SPORA memory read."""

from .open_base_memory import addressed_memory_controls
from .revision_routing import select_latest_revision, select_recorded_version


REFERENCE_CLASSES = ('current', 'first', 'second', 'third', 'fourth', 'fifth', 'before_latest', 'abstain')


def temporal_reference_controls(organism, state, key, reference):
    if reference not in REFERENCE_CLASSES:
        raise ValueError('Unsupported temporal reference')
    if reference == 'abstain':
        return None, {'status': 'abstain', 'reason': 'insufficient_temporal_evidence'}
    if reference == 'current':
        selection = {'status': 'experimental_candidate', 'event_time': None}
    elif reference == 'before_latest':
        selection = select_latest_revision(organism, state, key, 'before')
    else:
        ordinal = REFERENCE_CLASSES.index(reference)
        selection = select_recorded_version(organism, state, key, ordinal)
    if selection['status'] != 'experimental_candidate':
        return None, selection
    controls, _ = addressed_memory_controls(organism, state, key, selection['event_time'])
    return {'memory_state': state, **controls, 'current_only': False, 'use_cache': False}, selection
