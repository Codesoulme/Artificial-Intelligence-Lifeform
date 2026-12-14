"""Fetch and inspect a pinned CrossWOZ training archive; do not read its test set."""
from collections import Counter
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
import urllib.request
import zipfile
import ijson

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'df82c9fdff91b9b130f2d6b89110d3870ba6260e'
RELATIVE = 'data/crosswoz/train.json.zip'
API = f'https://api.github.com/repos/thu-coai/CrossWOZ/contents/{RELATIVE}?ref={REVISION}'
RAW = f'https://raw.githubusercontent.com/thu-coai/CrossWOZ/{REVISION}/{RELATIVE}'
OUTPUT = ROOT / 'runs/research/crosswoz-train-20261127-v1'


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'SPORA-research'}), timeout=60)


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with request(API) as response:
        meta = json.load(response)
    if meta.get('type') != 'file' or not 0 < meta['size'] <= 30_000_000:
        raise ValueError('Unexpected pinned source metadata')
    with request(RAW) as response:
        raw = response.read(30_000_001)
    git_blob = sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if len(raw) != meta['size'] or git_blob != meta['sha']:
        raise ValueError('Archive does not match pinned GitHub blob')
    fields, roles, role_fields = Counter(), Counter(), Counter()
    turns = dialogues_with_state = dialogues = 0
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive integrity check failed')
        names = archive.namelist()
        files = [item for item in archive.infolist() if not item.is_dir()]
        if len(files) != 1 or files[0].filename != 'train.json' or files[0].file_size > 500_000_000:
            raise ValueError('Unexpected archive members')
        with archive.open(files[0]) as source:
            for _, dialogue in ijson.kvitems(source, ''):
                dialogues += 1
                messages = dialogue.get('messages')
                if not isinstance(messages, list):
                    raise ValueError('Unexpected messages schema')
                contains_state = False
                for message in messages:
                    turns += 1
                    fields.update(message.keys())
                    role = message.get('role', '<missing>')
                    roles[role] += 1
                    for field in message:
                        role_fields[(role, field)] += 1
                    contains_state |= bool(message.get('user_state'))
                dialogues_with_state += contains_state
    report = {'repository': 'https://github.com/thu-coai/CrossWOZ', 'revision': REVISION,
              'relative_source': RELATIVE, 'source_url': RAW, 'github_blob_sha1': git_blob,
              'archive_sha256': sha256(raw).hexdigest(), 'archive_bytes': len(raw),
              'archive_members': names, 'dialogues': dialogues, 'turns': turns,
              'turn_roles': dict(roles), 'turn_fields': dict(fields),
              'role_fields': {f'{role}/{field}': n for (role, field), n in role_fields.items()},
              'dialogues_with_nonempty_user_state': dialogues_with_state,
              'limitations': ['Training archive only; source labels and their semantic accuracy not verified.',
                              'Task dialogue state is not automatically a durable personal fact.',
                              'Code repository license does not settle all underlying data rights.',
                              'No dialogue text is included in this summary or written to personal memory.']}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / 'train.json.zip').write_bytes(raw)
    (OUTPUT / 'source-inspection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
