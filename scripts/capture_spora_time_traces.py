"""Collect native prefixes before the later time question or its candidate labels are known."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import replay_spora_generation as audit
from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.event_ledger import EventLedger


# Every triple is rotated so a number sometimes serves as a distractor and sometimes as a fact.
FRAMES = (
    ('小敏昨天用的是{old}号柜，今天换成了{new}号柜。', '小敏用的是几号柜？'),
    ('今天小文值班在{new}号窗口，昨天在{old}号窗口。', '小文在哪个窗口值班？'),
    ('昨天小齐在{old}号教室上课，今天去了{new}号教室。', '小齐在哪间教室上课？'),
    ('小余今天坐在第{new}排，昨天坐在第{old}排。', '小余坐在第几排？'),
)
TRIPLES = ('268', '739', '481', '926')
BUDGET = 96


def cases():
    for frame, ((template, query), digits) in enumerate(zip(FRAMES, TRIPLES, strict=True)):
        for rotation in range(3):
            old, new, other = digits[rotation:]+digits[:rotation]
            text = template.format(old=old, new=new)
            yield dict(frame=frame, rotation=rotation, old=old, new=new, other=other, query=query,
                       request=dict(question=text+'请按时间整理这两条记录。', mode='off', reset=True,
                                    budget=BUDGET, record_experience=False))


def save(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    audit.torch.set_num_threads(2)
    audit.check_files()
    paths = [Path(__file__), Path(audit.__file__), ROOT/'scripts/deepseek_spora_runtime_chat.py',
             ROOT/'spora/generation_trace.py', ROOT/'scripts/verify_spora_generation_trace.py']
    sources = {str(p.relative_to(ROOT)): audit.sha(p) for p in paths}
    rows = list(cases())
    save(root/'cases.json', rows)
    chat = load_raw_free_chat()
    chat.generation_trace_path = root/'generation.sqlite3'
    turns = []
    for index, case in enumerate(rows):
        chat.free_history = []
        result = chat.free_answer(case['request']['question'], max_new_tokens=BUDGET, think_mode='raw',
                                  provenance_mode='off', record_experience=False)
        receipt = result['generation_trace']
        turns.append(receipt['turn'])
        print('captured', index+1, '/', len(rows), flush=True)
    with EventLedger.open(chat.generation_trace_path) as ledger:
        chain = ledger.verify()
    audit.check_files()
    if any(audit.sha(ROOT/p) != h for p, h in sources.items()):
        raise ValueError('Capture dependencies changed')
    save(root/'capture.json', dict(synthetic=True, publishable=False, chain=chain, turns=turns,
         cases=audit.sha(root/'cases.json'), sources=sources, seconds=time.perf_counter()-started))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
