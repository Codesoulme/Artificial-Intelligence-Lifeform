"""Local custody experiment for anchor rotation and verified checkpoint growth."""
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3

from scripts.verify_spora_anchor_handoff import check


@dataclass(frozen=True)
class Pin:
    version: int
    policy_sha256: str
    checkpoint_sha256: str

    def __post_init__(self):
        if type(self.version) is not int or not 1 <= self.version < 2**63:
            raise ValueError('Invalid policy version')
        for digest in (self.policy_sha256, self.checkpoint_sha256):
            if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
                raise ValueError('Invalid pin digest')


def _connect(path, mode):
    # A missing database must never silently restore the caller's old pin.
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=' + mode, uri=True)


def provision(path, trusted: Pin):
    """Initialize once from a separately trusted version and both digests."""
    Path(path).touch(exist_ok=False)
    with closing(_connect(path, 'rw')) as db, db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        db.execute('''CREATE TABLE custody (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL,
            policy TEXT NOT NULL, checkpoint TEXT NOT NULL)''')
        db.execute('INSERT INTO custody VALUES (1, ?, ?, ?)',
                   (trusted.version, trusted.policy_sha256, trusted.checkpoint_sha256))


def _current(db):
    rows = db.execute('SELECT version, policy, checkpoint FROM custody').fetchall()
    if len(rows) != 1:
        raise ValueError('Missing or ambiguous custody record')
    return Pin(*rows[0])


def confirm(path, trusted: Pin):
    """Compare with an independently retained latest receipt after reopening."""
    with closing(_connect(path, 'ro')) as db:
        if _current(db) != trusted:
            raise ValueError('Custody record differs from external pin')


def accept(path, previous: Pin, ledger, bundle, *, tokenizer, witness_public_key,
           journal=None, runtime_binding=None, at_utc=None, previous_ledger_events=None):
    """Recheck the entire public handoff, including retries, before taking the lock."""
    checked = check(ledger, bundle, tokenizer=tokenizer, witness_public_key=witness_public_key,
                    trusted_policy_sha256=previous.policy_sha256,
                    trusted_checkpoint_sha256=previous.checkpoint_sha256,
                    journal=journal, runtime_binding=runtime_binding, at_utc=at_utc,
                    previous_ledger_events=previous_ledger_events)
    successor = Pin(checked['version'], checked['next_policy_sha256'], checked['checkpoint_sha256'])
    if successor.version != previous.version + 1:
        raise ValueError('External version differs from signed policy')
    with closing(_connect(path, 'rw')) as db, db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        current = _current(db)
        if current == previous:
            db.execute('UPDATE custody SET version=?, policy=?, checkpoint=?',
                       (successor.version, successor.policy_sha256, successor.checkpoint_sha256))
        elif current != successor:
            raise ValueError('Stale or competing handoff')
    return successor
