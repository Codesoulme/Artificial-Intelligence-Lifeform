"""Replay from the original inputs with more time and compare explicit training context."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_oracle as trial

audit,prior,scope,torch = trial.audit,trial.prior,trial.scope,trial.torch
SOURCE = ROOT/'runs/research/spora-number-oracle-v1-20261214'
PIN = 'fdd052fc29e954e5c53cdf37485883f2fdcf493ed4d50f18fbcf475d28b70b20'
LIMIT = 512


def load(tok):
    obj = audit.pinned_json(SOURCE/'result.json',PIN)
    rows = trial.examples()
    prompts = prior.prompts(tok,[row[2] for row in rows])
    if (trial.bindings(rows,prompts)!=obj['bindings'] or audit.sha(SOURCE/'middle.pt')!=obj['features']
            or obj['files']['predicted']!=obj['files']['oracle']):
        raise ValueError('Unmatched original trial')
    router,bank = trial.restore(tok)
    features = torch.load(SOURCE/'middle.pt',weights_only=True,map_location='cpu')
    decisions = scope.route(router,features)
    roles = trial.assignments(decisions,rows)
    output = {arm:audit.pinned_json(SOURCE/(arm+'.json'),obj['files'][arm]) for arm in trial.ARMS}
    if (roles['predicted']!=roles['oracle'] or obj['predictions']!=decisions
            or trial.summarize(tok,roles,output)!=obj['summary']):
        raise ValueError('Original generation changed')
    indices = [i for i,r in enumerate(roles['oracle']) if r!=scope.OFF]
    context = prior.prompts(tok,[rows[i][2]+prior.NOTES[roles['oracle'][i]] for i in indices])
    inputs = dict(parent=prompts,predicted=prompts,context=context)
    bound = dict(previous=PIN,limit=LIMIT,script=audit.sha(Path(__file__)),synthetic=True,publishable=False,
                 inputs=audit.digest(audit.canonical(inputs).encode('utf-8')),indices=indices)
    return bound,inputs,roles['predicted'],bank,output


def generate(model,tok,prompts,bank,roles):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    sequences = []
    for i in range(0,len(prompts),8):
        ids,mask = prior.receipt.readout.batch(prompts[i:i+8],pad,model.device)
        with prior.transfer.intervene(model.model.layers[prior.LAYER],bank,roles[i:i+8],**prior.EDIT):
            result = model.generate(input_ids=ids,attention_mask=mask,pad_token_id=pad,
                eos_token_id=tok.eos_token_id,max_new_tokens=LIMIT,do_sample=False,num_beams=1,repetition_penalty=1.)
        for seq in result[:,ids.shape[1]:].tolist():
            if tok.eos_token_id in seq:
                stop = seq.index(tok.eos_token_id)+1
                if any(t!=pad for t in seq[stop:]):
                    raise ValueError('Unexpected padding')
                seq = seq[:stop]
            sequences.append(seq)
        print('completed',len(sequences),'/',len(prompts),flush=True)
    return sequences


def compare(tok,outputs,original,roles,indices):
    if set(outputs)!={'parent','predicted','context'} or indices!=[i for i,r in enumerate(roles) if r!=scope.OFF]:
        raise ValueError('Invalid context coverage')
    size = len(tok)
    report = {}
    for arm,seqs in outputs.items():
        expanded,unfinished,missing = [],[],[]
        positions = indices if arm=='context' else range(len(roles))
        for i,seq in zip(positions,seqs,strict=True):
            if (not 1<=len(seq)<=LIMIT or tok.eos_token_id in seq[:-1]
                    or (len(seq)<LIMIT and seq[-1]!=tok.eos_token_id)
                    or any(type(t)!=int or not 0<=t<size for t in seq)):
                raise ValueError('Invalid sequence')
            if arm!='context':
                old = original[arm]['sequences'][i]
                if seq[:prior.receipt.BUDGET]!=old:
                    raise ValueError(f'Original prefix changed: {arm} {i}')
                if len(seq)>len(old):
                    expanded.append(i)
                if roles[i]==scope.OFF and seq!=outputs['parent'][i]:
                    raise ValueError('Edit leaked past prefix')
            parsed = prior.receipt.split_output(tok,seq,True)
            if not parsed['ended']:
                unfinished.append(i)
            if parsed['status']!='observed':
                missing.append(i)
        report[arm] = dict(expanded=expanded,truncated=unfinished,missing=missing)
    return report


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--verify',metavar='SHA256')
    cli.add_argument('--answers',action='store_true')
    args = cli.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL,local_files_only=True,trust_remote_code=False)
    bound,inputs,roles,bank,old = load(tok)
    path = args.root/'result.json'
    if args.verify:
        obj = audit.pinned_json(path,args.verify)
        if obj['bindings']!=bound or set(obj['files'])!=set(inputs):
            raise ValueError('Changed context experiment')
        outputs = {name:audit.pinned_json(args.root/(name+'.json'),pin) for name,pin in obj['files'].items()}
    else:
        args.root.mkdir(exist_ok=False)
        audit.configure_cuda_reduction_precision()
        model = audit.transformers.AutoModelForCausalLM.from_pretrained(
            audit.MODEL,local_files_only=True,trust_remote_code=False,dtype=torch.float16,
            attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
        outputs,files = {},{}
        for name,prompts in inputs.items():
            print(name,flush=True)
            active = name=='predicted'
            outputs[name] = generate(model,tok,prompts,bank.to(model.device) if active else None,
                                     roles if active else [scope.OFF]*len(prompts))
            artifact = args.root/(name+'.json')
            prior.receipt.readout.short.save(artifact,outputs[name])
            files[name] = audit.sha(artifact)
            print(name,files[name],flush=True)
    report = compare(tok,outputs,old,roles,bound['indices'])
    if args.verify:
        if report!=obj['summary']:
            raise ValueError('Changed context summary')
        print('Verified prefix agreement and saved outputs, no new generation.')
    else:
        audit.check_files()
        if load(tok)[0]!=bound:
            raise ValueError('Source drift')
        prior.receipt.readout.short.save(path,dict(bindings=bound,files=files,summary=report,
            seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()))
        print(audit.sha(path))
    print(report)
    if args.answers:
        for name,seqs in outputs.items():
            positions = bound['indices'] if name=='context' else range(len(roles))
            for i,seq in zip(positions,seqs,strict=True):
                if name=='context' or i in report[name]['expanded']:
                    parsed = prior.receipt.split_output(tok,seq,True)
                    print(name,i,len(seq),parsed['ended'],' '.join(parsed['answer'].split()))


if __name__=='__main__':
    main()
