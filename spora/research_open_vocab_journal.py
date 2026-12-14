"""Persist open-vocabulary updates between native fast-weight checkpoints."""

import torch

from .continuous_bank_store import commit_banks, read_banks
from .durable import pack, sha
from .research_open_vocab_history import OpenVocabularyHistory
from .research_open_vocab_store import OpenVocabularyStore


def active_digest(state):
    active = (state.current, *state.pages[-1]) if state.pages else (state.current,)
    return sha(''.join(pack(tensor)[3] for tensor in active).encode('ascii'))


class JournalOpenVocabularyStore(OpenVocabularyStore):
    """An atomic matrix checkpoint plus a bounded suffix of projected updates."""

    format = 'spora-open-vocabulary-journal-v1'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_state = None
        self.tail = {}
        self.active_sha256 = None

    def _commit(self, state, registry, *, changed=(), hook=None, policy=None, update=None):
        self._validate_registry(registry, state.key_count)
        policy = policy or self.version_policy
        base, tail = self.base_state, dict(self.tail)
        writes, retired = (), ()
        if base is None:
            base = state
        elif update is not None:
            count = len(state.owners)
            if count != len(self.state.owners) + 1:
                raise ValueError('An update transaction must append exactly one event')
            if count % state.time_count == 0:
                base = state
                retired = tuple((0, 'update', event) for event in tail)
                tail = {}
                writes = changed
            else:
                tail[count - 1] = update.detach()
        elif state is not self.state:
            raise ValueError('Updating matrix state requires a journal entry')
        tip = self.active_sha256 if state is self.state else active_digest(state)
        banks = {('current', 0): base.current}
        banks.update({('update', event): tensor for event, tensor in tail.items()})
        payload = {'format': self.format, 'sources': self.sources, 'codec_seed': self.codec_seed,
                   'slots': state.slots, 'max_pages': state.max_pages, 'owners': state.owners,
                   'registry': registry, 'version_policy': policy, 'banks': banks,
                   'checkpoint_cursor': len(base.owners), 'active_sha256': tip,
                   'pages': [dict(history=matrix, precision=precision) for matrix, precision in base.pages]}
        revision, digests, written = commit_banks(self.path, payload, self.revision, self.digests,
                                                   changed=writes, retire=retired, hook=hook)
        self.state, self.registry, self.revision, self.digests = state, registry, revision, digests
        self.version_policy = policy
        self.base_state, self.tail, self.active_sha256 = base, tail, tip
        return {'revision': revision, 'tensor_bytes_written': written, 'journal_entries': len(tail)}

    def reload(self):
        data, revision, digests = read_banks(self.path)
        if (data['format'] != self.format or data['sources'] != self.sources or data['codec_seed'] != self.codec_seed
                or any(set(page) != {'history', 'precision'} for page in data['pages'])):
            raise ValueError('Journal and decoder are incompatible')
        checkpoint, owners = data['checkpoint_cursor'], data['owners']
        page_size = self.organism.config.time_count
        if (type(checkpoint) is not int or not isinstance(owners, list) or not 0 <= checkpoint <= len(owners)
                or (checkpoint < len(owners) and checkpoint // page_size != len(owners) // page_size)):
            raise ValueError('Journal is outside the checkpoint extent')
        events = range(checkpoint, len(owners))
        if set(data['banks']) != {('current', 0), *(('update', event) for event in events)}:
            raise ValueError('Journal has a missing or extra event')
        base = OpenVocabularyHistory.restore(self.organism, {
            'format': OpenVocabularyHistory.format, 'slots': data['slots'], 'max_pages': data['max_pages'],
            'owners': owners[:checkpoint], 'current': data['banks']['current', 0],
            'pages': [(page['history'], page['precision']) for page in data['pages']],
        })
        tail = {event: data['banks']['update', event] for event in events}
        state = base.fork()
        for event, target in tail.items():
            if not isinstance(target, torch.Tensor) or target.dtype != state.current.dtype:
                raise ValueError('Invalid journal update precision')
            state.write(owners[event], target)
        tip = active_digest(state)
        if tip != data['active_sha256']:
            raise ValueError('Journal replay differs from the committed fast weights')
        self._publish_loaded(data, state, revision, digests)
        self.base_state, self.tail, self.active_sha256 = base, tail, tip
        return self
