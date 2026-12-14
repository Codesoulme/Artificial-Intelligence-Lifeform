"""Read-only natural observation previews on an isolated individual."""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.spora_unknown_state_probe import fresh_controlled_state

OUT = ROOT / 'runs/deepseek-spora-observation-preview-audit-20261116.json'
TEXTS = ('小林偏爱的饮料是酸奶。', '小林林偏爱的饮料是咖啡。',
         '小林咖啡馆的招牌饮料是咖啡。')


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    paths = source_paths()
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    if hashes['base'] != runtime.WEIGHT_SHA:
        raise ValueError('Protected base mismatch')
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-preview-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'individual.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        chat.state = fresh_controlled_state(chat.organism)
        cursor = chat.state.cursor
        rows = []
        for text in TEXTS:
            result = chat.observe_text(text, preview=True)
            rows.append(result)
            if runtime.WORKING_CHECKPOINT.exists() or chat.state.cursor != cursor:
                raise ValueError('Preview changed persistent state or cursor')
            print(json.dumps({'text': text, 'address': result['candidate']['subject_key'],
                              'would_write': result['decision']['write']}, ensure_ascii=False), flush=True)
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'rows': rows, 'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'limitations': ['Three previously inspected examples, no independent evaluation.',
                              'Preview evaluates existing rules; a write decision is not proof of correct identity.',
                              'No commit, reload, crash injection or exhaustive in-memory mutation audit.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
