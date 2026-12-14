"""Interactive explicit writes and versioned reads for an isolated SPORA individual."""

import argparse
import sys
from pathlib import Path

from audit_awake_open_vocab_dialogue import DEFAULT_MEMORY, DialogueSession, load_dialogue
from audit_awake_open_vocab_history import SEED, SLOTS, token_ids
from spora.continuous_bank_store import read_banks
from spora.durable import RevisionConflict
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora.research_open_vocab_offers import OpenVocabularyOffers
from spora.research_open_vocab_store import FIELD_NAMES, OpenVocabularyStore, parse_statement


SENTENCE_HEAD = Path('runs/research/awake-open-vocab-sentence-v1/head.pt')


class LiveDialogue:
    def __init__(self, dialogue, store):
        self.dialogue, self.store = dialogue, store
        self.offers = OpenVocabularyOffers(store)
        self._refresh()

    def _refresh(self):
        self.dialogue.replace_memory(self.store.state, self.store.registry, indexed_versions=self.store.version_events())
        self.session = DialogueSession(self.dialogue)

    def propose_offer(self, name, field, value, *, turn, valid_through):
        return self.propose_offer_options(name, field, (value,), turn=turn, valid_through=valid_through)

    def propose_offer_options(self, name, field, values, *, turn, valid_through):
        revision = self.store.revision
        try:
            encoded = tuple(token_ids(self.dialogue.tokenizer, value) for value in values)
            return self.offers.propose_options(name, field, encoded, turn=turn, valid_through=valid_through)
        finally:
            if self.store.revision != revision:
                self._refresh()

    def active_offer_options(self, *, turn):
        revision = self.store.revision
        try:
            return self.offers.open_options(turn=turn)
        finally:
            if self.store.revision != revision:
                self._refresh()

    def confirm_offer(self, handle, *, scope, turn, authorized, option=None):
        revision = self.store.revision
        try:
            return self.offers.confirm(handle, scope=scope, turn=turn, authorized=authorized, option=option)
        finally:
            if self.store.revision != revision:
                self._refresh()

    def turn(self, text):
        try:
            self.store.assert_current()
        except RevisionConflict:
            self.store.reload()
            self._refresh()
        if not text.startswith('/'):
            return self.session.turn(text)
        self.session.pending = None
        command, _, body = text.partition(' ')
        body = body.strip()
        try:
            if command == '/登记':
                parts = body.split()
                if len(parts) != 2 or parts[1] not in FIELD_NAMES:
                    raise ValueError('用法为 /登记 姓名 饮品、岗位或会合地点。请选择其中一个事项。')
                stats = self.store.register(parts[0], FIELD_NAMES[parts[1]])
                answer = '已登记这个人的事项。'
                status = 'registered'
            elif command in ('/记住', '/更正'):
                correction = command == '/更正'
                name, field, value = parse_statement(body, correction=correction)
                stats = self.store.write(name, field, token_ids(self.dialogue.tokenizer, value), correction=correction)
                status = stats.pop('status')
                answer = {'unchanged': '这条记录已经是该值。', 'corrected': '已更正并保留旧版。',
                          'written': '已记住并保存。'}[status]
            else:
                return dict(action='rejected', answer='支持 /登记、/记住、/更正、/quit。')
        except (ValueError, RevisionConflict) as error:
            return dict(action='rejected', answer=str(error))
        if status != 'unchanged':
            self._refresh()
        return dict(action=status, answer=answer, **stats)


def open_live(path, init=False, *, source=DEFAULT_MEMORY, sentence_head=SENTENCE_HEAD, journal=False):
    path = Path(path).resolve()
    if init and path.exists():
        raise FileExistsError(path)
    if not init and not path.is_file():
        raise FileNotFoundError(path)
    if not init:
        data, _, _ = read_banks(path, load_tensors=False)
        journal = data['format'] == JournalOpenVocabularyStore.format
    dialogue, sources, _ = load_dialogue(source, [], sentence_head, phased=True)
    cls = JournalOpenVocabularyStore if journal else OpenVocabularyStore
    store = cls(path, dialogue.memory.organism, dialogue.vocab, sources, SEED)
    if init:
        store.create(SLOTS)
    else:
        store.reload()
    return LiveDialogue(dialogue, store)


def main(args):
    live = open_live(args.database, args.init, source=args.source, sentence_head=args.sentence_head,
                     journal=args.journal)
    for line in sys.stdin:
        question = line.strip()
        if question == '/quit':
            break
        if question:
            print(live.turn(question)['answer'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, required=True)
    parser.add_argument('--init', action='store_true', help='Create a new empty database')
    parser.add_argument('--journal', action='store_true', help='Use a replay journal when creating a database')
    parser.add_argument('--source', type=Path, default=DEFAULT_MEMORY)
    parser.add_argument('--sentence-head', type=Path, default=SENTENCE_HEAD)
    args = parser.parse_args()
    if args.journal and not args.init:
        parser.error('--journal is only used with --init')
    main(args)
