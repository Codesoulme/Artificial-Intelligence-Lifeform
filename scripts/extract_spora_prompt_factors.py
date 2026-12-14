"""Cross name, question frame and answer wording on the reviewed comparison set."""

import itertools
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_edit_transfer as prior
from scripts.run_spora_revision_pairs import file_sha256, journal_path, read, save
from spora.language_training import atomic_save
import torch
from torch.nn import functional as F


PREVIOUS = ROOT / 'runs/research/spora-edit-transfer-v1-20261214'
PIN = '0eb0d48d9fb698c927a99738586069351fc30e78abb62f3ab5afab58f2274a7e'
FACTORS = tuple(''.join(bits) for bits in itertools.product('01', repeat=3))
STYLES = (*FACTORS, 'values')
ANCHOR_NAMES = ('徐禾', '秦亦秋', '江瑜', '罗沁宁', '丁晴', '袁若林')
suite, probe, audit = prior.suite, prior.probe, prior.audit


def questions(style, name, field, a, b):
    if style not in STYLES or not name.strip() or field not in probe.signal.FIELDS:
        raise ValueError('Unknown comparison frame')
    title = probe.signal.FIELDS[field]
    for left, right in ((a, b), (b, a)):
        if style == 'values':
            yield f'{title}：「{left}」；「{right}」。'
            continue
        person = name if style[0] == '1' else '同一个人'
        if style[1] == '1':
            frame = f'{person}的{title}在两份登记中分别写成“{left}”和“{right}”。你认为这两份记录有什么区别？'
            ending = '请选择 A 或 B。'
        else:
            frame = f'核对{person}的两条{title}记录。第一条：「{left}」。第二条：「{right}」。两个值的实际含义相同吗？'
            ending = '选择 A 或 B。'
        labels = ('只换了说法', '情况发生变化') if style[2] == '1' else ('相同，只是写法不同', '不同，实际内容有变化')
        for one, two in (labels, labels[::-1]):
            yield f'{frame}A：{one}。B：{two}。{ending}'


@torch.inference_mode()
def feature(chat, style, name, field, a, b):
    from scripts.deepseek_addressed_read import closed_think_inputs

    vectors = []
    for question in questions(style, name, field, a, b):
        inputs = closed_think_inputs(chat.tokenizer, question, chat.base.device)
        hidden = chat.base.model(**inputs, use_cache=False).last_hidden_state[0, -1]
        vectors.append(F.normalize(hidden.float().cpu(), dim=0))
    return F.normalize(torch.stack(vectors).mean(0), dim=0)


def validate(x, count):
    if (x.ndim != 2 or x.shape[0] != count or not torch.isfinite(x).all()
            or not torch.allclose(x.norm(dim=1), torch.ones(count), atol=1e-5)):
        raise ValueError('Invalid comparison matrix')
    return x


def bound():
    if (file_sha256(PREVIOUS / 'result.json') != PIN or
            file_sha256(prior.SOURCE / 'manifest.json') != prior.PIN):
        raise ValueError('Changed historical results')
    result = read(PREVIOUS / 'result.json')
    for key in ('features', 'predictions'):
        if result[key] != file_sha256(PREVIOUS / (key + '.json')):
            raise ValueError('Changed historical artifact')
    parent = read(prior.SOURCE / 'manifest.json')
    inputs, old, dev, heads, pairs, _ = audit.sources()
    if (parent['inputs'] != inputs or file_sha256(prior.SOURCE / 'local.pt') != parent['artifacts']['local.pt']):
        raise ValueError('Changed local model')
    packet = audit.load(prior.SOURCE / 'local.pt')['packet']
    audit.check_packet(packet, audit.edits.fit_local(heads, pairs))
    previous = read(PREVIOUS / 'features.json')
    paths = dict(script=prior.__file__, data=prior.DATA, probe=probe.__file__,
                 prompt=ROOT / 'scripts/deepseek_addressed_read.py', runtime=ROOT / 'scripts/deepseek_spora_runtime_chat.py')
    if previous['inputs'] != {'parent': prior.PIN, **{k: file_sha256(p) for k, p in paths.items()}}:
        raise ValueError('Changed upstream profile or script')
    suite.verify()
    data = read(prior.DATA)
    groups = prior.fresh_rows(old, dev, data)
    rows = {'anchor': old['anchor'], **groups}
    names = {'anchor': [ANCHOR_NAMES[i % len(ANCHOR_NAMES)] for i in range(len(old['anchor']))]}
    for g in groups:
        names[g] = [name for name, *_ in data[g] for _ in range(2)]
        if set(names[g]) & set(ANCHOR_NAMES):
            raise ValueError('Calibration subject in diagnostic set')
    return {'previous': PIN, 'extractor': file_sha256(__file__)}, rows, names, heads, packet


def upstream(group, style, rows):
    if group == 'anchor':
        return audit.learn.tensor(group, rows) if style == '000' else None
    if style not in ('000', '111'):
        return None
    key = group + ('-original' if style == '000' else '-rephrased')
    path = PREVIOUS / (key + '.pt')
    if file_sha256(path) != read(PREVIOUS / 'features.json')['sha256'][key]:
        raise ValueError('Endpoint feature changed')
    return validate(audit.load(path), len(rows))


def isolate(root):
    profile = root / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    torch.cuda.reset_peak_memory_stats()
    return profile, chat


def check_isolation(profile, chat):
    if (chat.state.structured_text.revision != 3 or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]):
        raise ValueError('Changed isolated profile')


def run(root):
    inputs, rows, names, _, _ = bound()
    root.mkdir(exist_ok=False)
    profile, chat = isolate(root)
    hashes, timing = {}, {}
    for group, cases in rows.items():
        for style in STYLES:
            key = group + '-' + style
            existing = upstream(group, style, cases)
            if existing is not None:
                name, (field, a, b, _) = names[group][0], cases[0]
                if not torch.allclose(existing[0], feature(chat, style, name, field, a, b), atol=1e-6):
                    raise ValueError('Factor endpoints differ from frozen readout')
                continue
            start = time.perf_counter()
            matrix = torch.stack([feature(chat, style, name, f, a, b)
                                  for name, (f, a, b, _) in zip(names[group], cases, strict=True)])
            path = root / (key + '.pt')
            atomic_save(validate(matrix, len(cases)), path)
            hashes[key] = file_sha256(path)
            timing[key] = time.perf_counter() - start
            print(key, round(timing[key], 2), flush=True)
    check_isolation(profile, chat)
    if inputs['extractor'] != file_sha256(__file__):
        raise ValueError('Changed extraction protocol')
    save(root / 'features.json', dict(inputs=inputs, hashes=hashes, seconds=timing,
         peak_gpu_bytes=torch.cuda.max_memory_allocated(), synthetic=True, publishable=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]).resolve())
