from pathlib import Path
import hashlib, json, re, zipfile
root = Path(__file__).resolve().parent
files = json.loads((root/'manifest.json').read_bytes())
for name, expected in files.items():
    path = root/name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    if path.suffix == '.md':
        for link in re.findall(r'\]\(([^)]+)\)', path.read_text('utf8')):
            assert (path.parent/link).exists(), (name, link)
    if path.suffix == '.py':
        compile(path.read_bytes(), name, 'exec')
reports = list(root.glob('studies/*/evidence/report.json'))
assert len(reports) == 26
for report in reports:
    json.loads(report.read_bytes())
    json.loads(report.with_name('audit.json').read_bytes())
folder = root/'studies/allocate_1127/evidence'
scores = json.loads((folder/'audit.json').read_bytes())['scores']
rows = json.loads((folder/'report.json').read_bytes())
assert len(rows) == len(scores) == 3
for row, recorded in zip(rows, scores):
    assert len(row['results']) == 8
    for group, r in row['results'].items():
        assert r['compact']['correct'] == recorded[group]
        if group != 'random':
            assert r['compact']['correct'] >= .9*r['total']
            assert not any((r['flips'],r['unmarked'],r['invalid'],r['compact']['forgot']))
with zipfile.ZipFile(root/'studies/portable_1102/evidence/spora_control_1102.zip') as z:
    assert z.testzip() is None and len(z.namelist()) == 6
print('Verified',len(files),'files and',len(reports),'report pairs')
