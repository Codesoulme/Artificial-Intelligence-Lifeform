"""Negative control on a fixed synthetic fixture. Keep all modified rows in memory."""
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import replay_spora_generation as audit
from scripts.verify_spora_generation_trace import check_seal
from spora.generation_trace import marker, split_output


PLAN = ROOT/'data/spora-trace-witness-replay-v1.json'
PIN = 'c148a154305543968ef61014e5cd080f7465fea415126d6d80e139ec7c18b3cf'
FINGERPRINT = '7e48375c9070f77e94b176b0bfacca5116bc76022c47b5ecd2b36f23c59f0fa6'


def main(output):
    if output.exists():
        raise FileExistsError(output)
    session, = audit.pinned_json(PLAN, PIN)
    ledger = ROOT/session['ledger']
    audit.torch.set_num_threads(2)
    audit.configure_cuda_reduction_precision()
    memory_path = audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    report, finishes = audit.verified_snapshot(ledger, tok, expected_head=session['head'], journal=ROOT/session['journal'])
    seal = json.loads((ledger.parent/'witness.json').read_text(encoding='utf-8'))
    check_seal(report['snapshot'], seal, FINGERPRINT)
    if report['snapshot']['journal_sha256'] != session['journal_sha256']:
        raise ValueError('Journal fixture changed')
    model = audit.transformers.AutoModelForCausalLM.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False, torch_dtype=audit.torch.float16,
        attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    memory = audit.ProvenanceMemory.load(memory_path, model.get_input_embeddings().weight.detach(), tok)
    rows = audit.replay(session['requests'], finishes, tok, memory, model, full=True)
    _, start, finish = next(iter(finishes.values()))
    altered = deepcopy(finish)
    original = finish['outputs'][0]
    position = 64
    if original['boundary'] <= position or not original['answer']:
        raise ValueError('No suitable segment before the answer')
    tokens = altered['tokens'][0]
    tokens[position] = next(t for t in (marker(tok, 'A'), marker(tok, 'B')) if tokens[position] != t)
    edited = split_output(tok, tokens, True)
    altered['outputs'][0] = edited
    if edited['answer'] != original['answer'] or edited['reasoning'] == original['reasoning']:
        raise ValueError('Control must change only the pre-answer text')
    result = audit.check_generation(model, start, altered, full=True)
    if result['mismatch'] != position:
        raise ValueError('Failed to localize the deliberate substitution')
    audit.check_files()
    summary = dict(synthetic=True, publishable=False, plan_sha256=PIN, snapshot=report['snapshot'],
                   script_sha256=audit.sha(Path(__file__)), replay_sha256=audit.sha(Path(audit.__file__)),
                   clean=rows, control=result, replaced_index=position, same_answer=True, faithfulness='untested')
    with output.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2)
    print('Control first mismatch', result['mismatch'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
