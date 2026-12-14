"""Incrementally commit open-vocabulary history and field ownership together."""

from pathlib import Path
import re

from .continuous_bank_store import bank_revision, commit_banks, read_banks
from .durable import RevisionConflict
from .research_continuous_observation import AMBIGUOUS, REGISTERED_NAME, can_register
from .research_open_vocab_dialogue import FIELDS, read_tokens
from .research_open_vocab_history import OpenVocabularyHistory


FIELD_NAMES = {'饮品': 'drink', '岗位': 'work', '会合地点': 'place'}
_STATEMENT = re.compile(r'(?P<name>[\u4e00-\u9fff]{2,4})的(?P<field>饮品|岗位|会合地点)'
                        r'(?P<verb>改为|改成|是)(?P<value>[\u4e00-\u9fffA-Za-z0-9]{1,30})[。.]?')


def parse_statement(text, *, correction):
    match = _STATEMENT.fullmatch(text.strip())
    if match is None or AMBIGUOUS.search(match['value']) or (match['verb'] != '是') != correction:
        raise ValueError('请明确写出已登记的人物、事项和一个确定值。')
    return match['name'], FIELD_NAMES[match['field']], match['value']


class OpenVocabularyStore:
    format = 'spora-open-vocabulary-bank-v1'
    distinct_writes = 'verified-distinct-v1'

    def __init__(self, path, organism, vocabulary, sources, codec_seed):
        self.path = Path(path).resolve()
        self.organism, self.vocab = organism, vocabulary
        self.sources, self.codec_seed = dict(sources), codec_seed
        self.state, self.registry, self.revision, self.digests = None, [], None, {}
        self.version_policy = None

    def create(self, slots, *, state=None, registry=()):
        if self.path.exists():
            raise FileExistsError(self.path)
        candidate = state if state is not None else OpenVocabularyHistory(self.organism, slots)
        if candidate.organism is not self.organism or candidate.slots != slots:
            raise ValueError('Initial state uses another memory layout')
        policy = self.distinct_writes if not candidate.owners else None
        self._commit(candidate, list(registry), policy=policy)
        return self

    def reload(self):
        data, revision, digests = read_banks(self.path)
        if (data['format'] != self.format or data['sources'] != self.sources
                or data['codec_seed'] != self.codec_seed or set(data['banks']) != {('current', 0)}
                or any(set(page) != {'history', 'precision'} for page in data['pages'])):
            raise ValueError('Database and decoder are incompatible')
        state = OpenVocabularyHistory.restore(self.organism, {
            'format': OpenVocabularyHistory.format, 'slots': data['slots'], 'max_pages': data['max_pages'],
            'owners': data['owners'], 'current': data['banks']['current', 0],
            'pages': [(page['history'], page['precision']) for page in data['pages']],
        })
        return self._publish_loaded(data, state, revision, digests)

    def _publish_loaded(self, data, state, revision, digests):
        self._validate_registry(data['registry'], state.key_count)
        policy = data.get('version_policy')
        if policy not in (None, self.distinct_writes):
            raise ValueError('Unknown history version policy')
        if policy == self.distinct_writes and not set(state.owners) <= {row['key'] for row in data['registry']}:
            raise ValueError('Verified history contains an unenrolled address')
        if policy is None and self._legacy_is_distinct(state, data['registry']):
            policy = self.distinct_writes
        self.state, self.registry, self.revision, self.digests = state, data['registry'], revision, digests
        self.version_policy = policy
        return self

    def _legacy_is_distinct(self, state, registry):
        # Older live databases lack the marker. Only use their address sequence
        # as version metadata after validating actual reads, including the tail.
        enrolled = {row['key'] for row in registry}
        if not set(state.owners) <= enrolled:
            return False
        latest = {}
        for event, key in enumerate(state.owners):
            tokens = read_tokens(state, self.vocab, key, event)
            if tokens is None or tokens == latest.get(key):
                return False
            latest[key] = tokens
        return all(read_tokens(state, self.vocab, key, None) == tokens for key, tokens in latest.items())

    def version_events(self):
        if self.version_policy != self.distinct_writes:
            return None
        versions = {row['key']: [] for row in self.registry}
        for event, key in enumerate(self.state.owners):
            versions[key].append(event)
        return versions

    def assert_current(self):
        if self.state is None or bank_revision(self.path) != self.revision:
            raise RevisionConflict('记忆已有新修订，请重新加载。')

    @staticmethod
    def _validate_registry(registry, key_count):
        bindings, keys, names = set(), set(), set()
        if not isinstance(registry, list):
            raise ValueError('Invalid address registry')
        for row in registry:
            if not isinstance(row, dict) or set(row) != {'name', 'field', 'key'}:
                raise ValueError('Invalid address record')
            name, field, key = row['name'], row['field'], row['key']
            if (not isinstance(name, str) or not REGISTERED_NAME.fullmatch(name) or field not in FIELDS
                    or type(key) is not int or not 0 <= key < key_count
                    or key in keys or (name, field) in bindings):
                raise ValueError('Invalid or duplicate address binding')
            if name not in names and not can_register(name, names):
                raise ValueError('Overlapping registered names')
            keys.add(key)
            bindings.add((name, field))
            names.add(name)

    def _commit(self, state, registry, *, changed=(), hook=None, policy=None, update=None):
        self._validate_registry(registry, state.key_count)
        policy = policy or self.version_policy
        payload = {'format': self.format, 'sources': self.sources, 'codec_seed': self.codec_seed,
                   'slots': state.slots, 'max_pages': state.max_pages, 'owners': state.owners,
                   'registry': registry, 'version_policy': policy, 'banks': {('current', 0): state.current},
                   'pages': [dict(history=values, precision=precision) for values, precision in state.pages]}
        revision, digests, written = commit_banks(self.path, payload, self.revision, self.digests,
                                                   changed=changed, hook=hook)
        self.state, self.registry, self.revision, self.digests = state, registry, revision, digests
        self.version_policy = policy
        return {'revision': revision, 'tensor_bytes_written': written}

    def register(self, name, field):
        self.assert_current()
        if not isinstance(name, str) or not REGISTERED_NAME.fullmatch(name) or field not in FIELDS:
            raise ValueError('需要两到四个汉字的姓名和一个支持的事项。')
        if any(row['name'] == name and row['field'] == field for row in self.registry):
            raise ValueError('该人物的这个事项已经登记。')
        used = {row['key'] for row in self.registry} | set(self.state.owners)
        key = next((key for key in range(self.state.key_count) if key not in used), None)
        if key is None:
            raise ValueError('没有空闲的事项地址。')
        return {'key': key, **self._commit(self.state, [*self.registry, dict(key=key, name=name, field=field)])}

    def write(self, name, field, ids, *, correction, hook=None):
        self.assert_current()
        key = next((row['key'] for row in self.registry if (row['name'], row['field']) == (name, field)), None)
        if key is None:
            raise ValueError('该人物的这个事项尚未登记。')
        tokens = tuple(ids)
        previous = read_tokens(self.state, self.vocab, key, None)
        if key in self.state.owners and previous is None:
            raise ValueError('旧值无法可靠读回，写入暂缓。')
        if previous == tokens:
            return {'status': 'unchanged', 'revision': self.revision, 'tensor_bytes_written': 0}
        if bool(previous is not None) != correction:
            raise ValueError('初次写入请用记住，替换已有值请用更正。')
        candidate = self.state.fork()
        update = self.vocab.encode(list(tokens), candidate.slots).to(candidate.current)
        event = candidate.write(key, update)
        for address in (None, event):
            if read_tokens(candidate, self.vocab, key, address) != tokens:
                raise ValueError('新值无法从矩阵完整读回，写入暂缓。')
        enrolled = {row['key'] for row in self.registry}
        for other in enrolled - {key}:
            if read_tokens(self.state, self.vocab, other, None) != read_tokens(candidate, self.vocab, other, None):
                raise ValueError('写入改变了另一事项的当前值，已拒绝。')
        first = event // candidate.time_count * candidate.time_count
        for when in range(first, event):
            owner = self.state.owners[when]
            if owner in enrolled:
                before = read_tokens(self.state, self.vocab, owner, when)
                if before is None or read_tokens(candidate, self.vocab, owner, when) != before:
                    raise ValueError('无法确认原有历史值完整，写入暂缓。')
        page = 1 + event // candidate.time_count
        stats = self._commit(candidate, self.registry, changed=((0, 'current', 0), (page, 'history', 1),
                                                               (page, 'precision', 1)), hook=hook, update=update)
        return {'status': 'corrected' if correction else 'written', 'event': event, **stats}
