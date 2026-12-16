"""Ask the complementary status question on the sealed dual-role inputs."""
from pathlib import Path

from scripts import probe_spora_dual_confirmation as probe
from scripts.score_spora_dual_confirmation import STUDY

SOURCE = '4882fb80f8003e53cc87d9f20e9c87dea748ebf68c6293c93824da2152434eed'


def complement(tok, ids):
    question = tok.decode(ids)
    if question.count('是否仍然有效？') != 1:
        raise ValueError('Missing status question')
    new = question.replace('是否仍然有效？', '是否已经撤销？')
    tokens = tok.encode(new, add_special_tokens=False)
    if tok.decode(tokens) != new or sum(a != b for a,b in zip(ids,tokens,strict=True)) != 2:
        raise ValueError('Unmatched polarity control')
    return tokens


def main():
    probe.torch.set_num_threads(2)
    tok = probe.base.audit.transformers.AutoTokenizer.from_pretrained(probe.runner.loader.MODEL,local_files_only=True)
    original = probe.pinned(STUDY/'result.json',SOURCE)
    plan = probe.pinned(STUDY/'plan.json',original['plan'])
    weights = probe.runner.loader.MODEL/'model.safetensors'
    if probe.plan(STUDY,tok) != plan or probe.sha(weights) != plan['model']:
        raise ValueError('Changed source')
    inputs = [complement(tok,row) for row in plan['inputs'][::2]]
    script = probe.sha(Path(__file__))
    root = STUDY/'polarity'
    root.mkdir(exist_ok=False)
    probe.save(root/'plan.json',dict(source=SOURCE,script=script,inputs=inputs))
    digest = probe.sha(root/'plan.json')
    model = probe.runner.load_model()
    outputs = []
    for i,row in enumerate(inputs,1):
        tokens = probe.base.generate(model,tok,row)
        _,status = probe.base.first_sentence(tok,tokens)
        outputs.append(dict(tokens=tokens,truncated=status=='truncated'))
        if i%16 == 0:
            print(i,'of',len(inputs),flush=True)
    peak = probe.torch.cuda.max_memory_allocated()
    if (peak > plan['cap'] or probe.sha(weights) != plan['model'] or probe.plan(STUDY,tok) != plan
            or probe.sha(Path(__file__)) != script or probe.sha(root/'plan.json') != digest):
        raise ValueError('Run integrity failure')
    probe.save(root/'outputs.json',outputs)
    probe.save(root/'result.json',dict(plan=digest,outputs=probe.sha(root/'outputs.json'),peak=peak))
    print(probe.sha(root/'result.json'),peak)


if __name__ == '__main__':
    main()
