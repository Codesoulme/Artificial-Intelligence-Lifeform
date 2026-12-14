"""Replay a separately supplied, ordered record of local DeepSeek requests. No writes to profiles."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'runs/open-base-deps')]

import torch
import transformers
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from scripts.verify_spora_generation_trace import verified_snapshot
from spora.chat_template_text import render_chat_text
from spora.event_ledger import canonical, digest
from spora.numeric_policy import configure_cuda_reduction_precision
from spora.provenance import formation_facts, is_provenance_question, provenance_response_intent
from spora.provenance_memory import ProvenanceMemory


BASELINE = ROOT/'runs/deepseek-r1-1.5b-baseline-20261109.json'
MANIFEST = ROOT/'configs/spora-free-chat-runtime-v1.json'
BASELINE_PIN = 'c183282e16926977098d9f4ba1576b498cc7f4b5778f5f0477fc11d02e1a308e'
MANIFEST_PIN = '83fa15266fbf631cc398dc8fffaf195c825d6dc2046c1c0fdb8ebca7fa31be1a'


def pinned_json(path, pin):
    raw = path.read_bytes()
    if digest(raw) != pin:
        raise ValueError(f'Changed input: {path.name}')
    return json.loads(raw)


def check_files():
    files = pinned_json(BASELINE, BASELINE_PIN)['model_files_sha256']
    memory = pinned_json(MANIFEST, MANIFEST_PIN)['provenance_memory']
    if set(p.name for p in MODEL.iterdir() if p.is_file()) != set(files):
        raise ValueError('Unexpected model files')
    if files['model.safetensors'] != WEIGHT_SHA or any(sha(MODEL/name) != h for name, h in files.items()):
        raise ValueError('Changed model, tokenizer or generation configuration')
    if sha(ROOT/memory['path']) != memory['sha256']:
        raise ValueError('Changed provenance memory')
    return ROOT/memory['path']


def reconstruct(request, history, tokenizer, memory):
    """Rebuild the supported CLI inputs without calling the original chat or its router."""
    fields = {'question', 'mode', 'reset', 'budget'}
    if set(request) not in (fields, fields | {'record_experience'}):
        raise ValueError('Unexpected request fields')
    question, mode = request['question'], request['mode']
    budget = request['budget']
    if (type(request['reset']) is not bool or type(budget) is not int or not 1 <= budget <= 512
            or not isinstance(question, str) or not question.strip() or mode not in ('off', 'auto')):
        raise ValueError('Unsupported request')
    if request['reset']:
        history.clear()
    if sum(len(m['content']) for m in history) > 6000:
        raise ValueError('History truncation requires a separate replay policy')
    messages = [*history, dict(role='user', content=question)]
    facts, forced, route = [], [], 'off'
    if mode == 'auto':
        if is_provenance_question(question):
            if provenance_response_intent(question) == 'expand':
                raise ValueError('Mixed forced prefix and generation not supported')
            route = 'memory_copy'
            facts = [row['id'] for row in memory.retrieve(question, 1)]
            forced = memory.copy_token_ids(question, 1)
            budget = max(budget, len(forced))
        else:
            route = 'formation'
            facts = [fact['id'] for fact in formation_facts()]
        evidence = '\n'.join(['从结构化来源记忆读取到的事实：',
                              *['- '+memory.read(key) for key in facts],
                              '这些是来源事实，不是角色设定或行为规则。'])
        if route == 'formation':
            messages.insert(0, dict(role='system', content=evidence))
        else:
            messages[-1]['content'] = evidence + '\n\n用户问题：' + question
    text = render_chat_text(tokenizer, messages)
    if forced:
        text += '</think>\n\n'
    options = dict(max_new_tokens=budget, do_sample=False, num_beams=1, repetition_penalty=1.0,
                   pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                   eos_token_id=tokenizer.eos_token_id)
    context = dict(base_sha256=WEIGHT_SHA, route=route, facts=facts, forced_prefix=forced,
                   layers=[], projections=[], adapter=False, reflection_sources=[], structural_memory=False,
                   structural_evidence=None, structural_miss=None, options=options,
                   processors=['MemorySequenceLogitsProcessor'] if forced else [])
    if 'record_experience' in request:
        if type(request['record_experience']) is not bool:
            raise ValueError('Expected an explicit journal policy')
        context.update(question_sha256=digest(question.encode('utf-8')),
                       record_experience=request['record_experience'])
    return dict(prompt=tokenizer.encode(text, add_special_tokens=False), native=not forced,
                count=1, streamed=True, context=context)


def first_difference(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                None if len(left) == len(right) else min(len(left), len(right)))


@torch.inference_mode()
def check_generation(model, start, finish, *, full):
    context = start['context']
    prompt, options = start['prompt'], context['options']
    tokens = finish['tokens'][0]
    if context['forced_prefix']:
        return dict(method='memory', mismatch=first_difference(context['forced_prefix'], tokens))
    eos = options['eos_token_id']
    budget = options['max_new_tokens']
    if (not tokens or len(tokens) > budget or eos in tokens[:-1]
            or (tokens[-1] != eos and len(tokens) != budget)):
        raise ValueError('Unexpected stop position')
    if any(type(t) is not int or not 0 <= t < model.config.vocab_size for t in tokens):
        raise ValueError('Invalid recorded token')
    # Each causal logit at p predicts p+1. The last supplied token is deliberately omitted.
    sequence = torch.tensor([prompt+tokens[:-1]], device=model.device)
    logits = model(input_ids=sequence, use_cache=False, logits_to_keep=len(tokens)).logits[0]
    if not torch.isfinite(logits).all():
        raise ValueError('Nonfinite replay logits')
    predicted = logits.argmax(-1).tolist()
    del logits
    diffs = [i for i, (a, b) in enumerate(zip(tokens, predicted, strict=True)) if a != b]
    row = dict(parallel_differences=diffs, method='parallel', mismatch=None)
    if full or diffs:
        # A different matrix shape can round differently. Resolve via original decoding, not a tolerance.
        inputs = torch.tensor([prompt], device=model.device)
        generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), **options)
        row.update(method='regenerated', mismatch=first_difference(generated[0, len(prompt):].tolist(), tokens))
    return row


def replay(requests, finishes, tokenizer, memory, model, *, full=False):
    if not isinstance(requests, list) or not requests or len(requests) != len(finishes):
        raise ValueError('Request count does not match completed turns')
    history, rows = [], []
    for i, (request, (turn, start, finish)) in enumerate(zip(requests, finishes.values(), strict=True)):
        expected = reconstruct(request, history, tokenizer, memory)
        if canonical(start) != canonical(expected):
            position = first_difference(expected['prompt'], start['prompt'])
            raise ValueError(f'Input or decode policy mismatch at turn {i}; first prompt difference: {position}')
        result = check_generation(model, expected, finish, full=full)
        item = finish['outputs'][0]
        result.update(turn=turn, status=item['status'], tokens=len(finish['tokens'][0]),
                      ended=item['ended'], has_answer=bool(item['answer']))
        rows.append(result)
        print(i, result, flush=True)
        if result['mismatch'] is not None:
            raise ValueError(f"Different generation at turn {i}, token {result['mismatch']}")
        if item['ended'] and item['answer']:
            history.extend([dict(role='user', content=request['question']), dict(role='assistant', content=item['answer'])])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plan', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--full', action='store_true', help='Regenerate every unforced sequence')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = pinned_json(args.plan, args.plan_sha256)
    if not isinstance(plan, list) or not plan:
        raise ValueError('Expected one or more isolated sessions')
    started = time.perf_counter()
    torch.set_num_threads(2)
    configure_cuda_reduction_precision()
    dependencies = [Path(__file__), ROOT/'scripts/verify_spora_generation_trace.py',
                    ROOT/'spora/generation_trace.py', ROOT/'spora/chat_template_text.py',
                    ROOT/'spora/provenance.py', ROOT/'spora/provenance_memory.py',
                    ROOT/'spora/event_ledger.py', ROOT/'spora/numeric_policy.py']
    sources = {str(p.relative_to(ROOT)): sha(p) for p in dependencies}
    memory_path = check_files()
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16,
        attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    memory = ProvenanceMemory.load(memory_path, model.get_input_embeddings().weight.detach(), tok)
    sessions = []
    for session in plan:
        journal = ROOT/session['journal'] if 'journal' in session else None
        if not isinstance(session['head'], str) or len(session['head']) != 64:
            raise ValueError('Missing independently pinned session head')
        report, finishes = verified_snapshot(ROOT/session['ledger'], tok, expected_head=session['head'], journal=journal)
        if journal is not None and report['snapshot']['journal_sha256'] != session['journal_sha256']:
            raise ValueError('Different value journal')
        rows = replay(session['requests'], finishes, tok, memory, model, full=args.full)
        sessions.append(dict(snapshot=report['snapshot'], rows=rows))
    check_files()
    if any(sha(p) != sources[str(p.relative_to(ROOT))] for p in dependencies):
        raise ValueError('Replay dependency changed during verification')
    result = dict(format='spora-greedy-replay-v1', sessions=sessions, plan_sha256=args.plan_sha256,
                  sources=sources,
                  baseline_sha256=BASELINE_PIN, manifest_sha256=MANIFEST_PIN, script_sha256=sha(Path(__file__)),
                  torch=torch.__version__, transformers=transformers.__version__, device=torch.cuda.get_device_name(),
                  seconds=time.perf_counter()-started, peak_allocated=torch.cuda.max_memory_allocated(),
                  full=args.full, faithfulness='untested', publishable=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
