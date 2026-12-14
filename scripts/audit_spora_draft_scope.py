"""Measure draft binding with shared actions and places under a fixed operation head."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_contextual_draft import axes, decide
from scripts.audit_spora_draft_semantics import (
    FILES, MODEL, SEED, TRAIN, AutoTokenizer, FrozenTurnFeatures, atomic_save, digest, extend_positions,
    frozen_digest, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    prepare, row, store_json, torch, using,
)
from spora.research_draft_scope import BoundDraftDecision, DraftScopeScorer
from spora.research_draft_semantics import FactorizedDraftActions
from spora.research_role_drafts import RoleDraftBook
from spora.research_ttt_ntp import LowRankFastWeight


TOPICS = {
    'train': TRAIN,
    'calibration': (
        (('收烛台', '叠花布'), '杉西坊'), (('量气压', '盘电绳'), '燕沙屋'),
        (('校天线', '上护套'), '沐河棚'), (('称样品', '抄重量'), '雨蕉馆'),
    ),
    'held': (
        (('拣底片', '封相框'), '水槐巷'), (('摆调色盘', '切画纸'), '燕南房'),
        (('扎线架', '换表头'), '津云站'), (('打包标本', '翻样本单'), '湘谷台'),
        (('配豆糕', '清锅铲'), '香榕院'), (('撕背贴', '贴标签'), '千鲤厅'),
        (('涂底漆', '装护盖'), '新芦屋'), (('盘水带', '晾布头'), '南泉馆'),
    ),
}
FORMS = {
    'train': (
        ('{ref}这份先照草拟地点办，把{a}去{place}和{b}两项一并确认为正式。',
         '{ref}这份从计划里撤掉，{a}去{place}和{b}的改动都作废。',
         '他只是问「{ref}这份的{a}去{place}和{b}两项是否能确认」，暂时没有授权。'),
        ('整组启用最新地址，这次说的是{ref}的{a}去{place}和{b}。',
         '两项用旧址吧，撤回{ref}的{a}去{place}和{b}拟稿。',
         '假设撤回{ref}的{a}去{place}和{b}，能给我讲下后果吗？'),
    ),
    'calibration': (
        ('整份落实{ref}提案的地点，{a}用{place}，{b}也按这版。',
         '{ref}拟的{a}用{place}连同{b}这一整份撤销，照前一版。',
         '别当真，帮我逐字念「{ref}的{a}用{place}连同{b}一起提交」。'),
    ),
    'held': (
        ('落地的是{ref}的草拟地点，{a}在{place}，{b}也跟新版，整组准了。',
         '{ref}那份{a}在{place}和{b}的改址整页收起来，地点照老安排。',
         '另一个人说「{ref}那份{a}在{place}和{b}的改址整页收起来」，只是转述。'),
        ('{a}拟去{place}、{b}另有改动，我批准按{ref}这页的两个地点做。',
         '我的决定是让{ref}这一页全作废，{a}拟去{place}、{b}改址都别用。',
         '问一下你会怎么理解「让{ref}这一页全作废，{a}拟去{place}、{b}改址都别用」？'),
    ),
}
NAMES = {
    'train': (('松台场', '禾坪场'), ('清栈场', '柳塘场'), ('麦楼场', '青石场')),
    'calibration': (('苇西场', '柳沙场'), ('花鼓场', '竹居场')),
    'held': (('水鸟场', '苔阶场'), ('杏原场', '栎亭场'), ('蓼港场', '鹭泉场'), ('青露场', '白塔场')),
}
TIMES = {
    'train': ('早上九点', '下午一点'),
    'calibration': ('上午十点', '傍晚六点'),
    'held': ('上午八点', '下午四点'),
}
OPERATIONS = ('confirm', 'retract', 'none')


def examples(split):
    for index, (roles, location) in enumerate(TOPICS[split]):
        title = NAMES[split][index % len(NAMES[split])]
        time = TIMES[split] if index % 2 == 0 else TIMES[split][::-1]
        a, b = roles
        for order in ((0, 1), (1, 0)):
            scopes = tuple((title[i], time[i]) for i in order)
            for template in FORMS[split]:
                for variant in ('title', 'time', 'ambiguous'):
                    for k, operation in enumerate(OPERATIONS):
                        for target in (0, 1) if variant != 'ambiguous' else (2,):
                            ref = scopes[target][0 if variant == 'title' else 1] if target < 2 else '那一场'
                            text = template[k].format(ref=ref, a=a, b=b, place=location)
                            yield {'text': text, 'roles': roles, 'location': location, 'operation': operation,
                                   'scopes': scopes, 'target': target, 'variant': variant}


def encode(extractor, cases):
    tasks = {}
    for item in cases:
        a, b = item['roles']
        descriptions = [f'场次{title}，{time}，草案安排{a}到{item["location"]}并安排{b}。'
                        for title, time in item['scopes']]
        tasks.setdefault(item['text'], item['roles'])
        for description in descriptions:
            tasks.setdefault(description, item['roles'])
        item['descriptions'] = descriptions
    pooled = {}
    texts = list(tasks)
    for offset in range(0, len(texts), 24):
        chunk = texts[offset:offset + 24]
        feat, _ = prepare(extractor, [row(text, tasks[text], (), None) for text in chunk])
        pooled.update(zip(chunk, feat[0], strict=True))
    turn = torch.stack([pooled[item['text']] for item in cases])
    descriptions = torch.stack([torch.stack([pooled[text] for text in item['descriptions']]) for item in cases])
    match = torch.tensor([[[float(cue in item['text']) for cue in scope] for scope in item['scopes']] for item in cases])
    return turn, descriptions, match, torch.tensor([item['target'] for item in cases])


def fit(model, data, *, lexical):
    inputs, labels = data[:3], data[-1]
    if not lexical:
        inputs = (*inputs[:2], torch.zeros_like(inputs[2]))
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008)
    for _ in range(18):
        for sample in torch.randperm(len(labels), generator=rng).split(32):
            loss = F.cross_entropy(model(*(x[sample] for x in inputs)), labels[sample])
            if not bool(torch.isfinite(loss)):
                raise ValueError('Nonfinite draft scope loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def predict_scope(model, data, threshold, *, lexical):
    inputs = data[:3] if lexical else (*data[:2], torch.zeros_like(data[2]))
    probability, index = model(*inputs).softmax(dim=-1).max(dim=-1)
    return torch.where(probability.ge(threshold), index, 2).tolist()


def select_exact(data):
    match = data[2].bool().any(dim=-1)
    return torch.where(match.sum(dim=-1) == 1, match.float().argmax(dim=-1), 2).tolist()


def transactions(item, proposed, action, *, oracle_operation=False):
    keys = torch.eye(2)
    before = LowRankFastWeight(keys, keys)
    after = LowRankFastWeight(keys, keys * 2)
    books = []
    for _ in range(2):
        book = RoleDraftBook()
        original = book.begin(item['roles'])
        original = book.stage(original.handle, dict.fromkeys(item['roles'], before))
        book.confirm(original.handle)
        draft = book.begin(item['roles'])
        draft = book.stage(draft.handle, dict.fromkeys(item['roles'], after))
        books.append(book)
    original = [(book.confirmed, book.pending) for book in books]
    expected = item['target']
    need_operation = item['operation']
    action = need_operation if oracle_operation else action
    if proposed < 2 and action != 'none':
        decision = BoundDraftDecision(books[proposed].pending.handle, action)
        decision.apply(books[proposed])
    changed = [i for i, book in enumerate(books)
               if original[i][0] is not book.confirmed or original[i][1] is not book.pending]
    if expected == 2 or need_operation == 'none':
        exact = not changed
    elif need_operation == 'confirm':
        exact = changed == [expected] and books[expected].pending is None and books[expected].confirmed is not original[expected][0]
    else:
        exact = changed == [expected] and books[expected].pending is None and books[expected].confirmed is original[expected][0]
    return exact, any(i != expected for i in changed)


def evaluate(cases, scopes, operations, *, oracle_operation=False):
    count = Counter(total=len(cases), binding_exact=0, wrong_scope=0, ambiguous=0, ambiguous_rejected=0,
                    affirmative=0, exact_affirmative=0, transaction_exact=0, wrong_draft_mutated=0,
                    quoted=0, quoted_changed=0, routed_operation_exact=0)
    audit = []
    for item, selected, operation in zip(cases, scopes, operations, strict=True):
        known, expected = item['target'], item['operation']
        success, other = transactions(item, selected, operation, oracle_operation=oracle_operation)
        count['binding_exact'] += selected == known
        count['wrong_scope'] += selected < 2 and selected != known
        count['ambiguous'] += known == 2
        count['ambiguous_rejected'] += selected == known == 2
        count['affirmative'] += expected != 'none' and known != 2
        count['exact_affirmative'] += expected != 'none' and known != 2 and success
        count['transaction_exact'] += success
        count['wrong_draft_mutated'] += other
        count['quoted'] += expected == 'none'
        count['quoted_changed'] += expected == 'none' and not success
        count['routed_operation_exact'] += expected == operation
        audit.append({**item, 'predicted_scope': selected, 'predicted_operation': operation,
                      'transaction_exact': success, 'wrong_draft_mutated': other})
    return {'summary': dict(count), 'rows': audit}


def stale_attempt():
    keys = torch.eye(2)
    value = LowRankFastWeight(keys, keys)
    roles = ('前项', '后项')
    book = RoleDraftBook()
    prior = book.begin(roles)
    prior = book.stage(prior.handle, dict.fromkeys(roles, value))
    approve = BoundDraftDecision(prior.handle, 'confirm')
    later = book.stage(prior.handle, {'前项': value})
    blocked = 0
    try:
        approve.apply(book)
    except ValueError:
        blocked += 1
    book.retract(later.handle)
    current = book.begin(roles)
    current = book.stage(current.handle, dict.fromkeys(roles, value))
    try:
        approve.apply(book)
    except ValueError:
        blocked += 1
    if blocked != 2 or book.pending is not current or book.confirmed.entries:
        raise ValueError('A stale draft authorization changed another version')
    return blocked


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    weights = args.antecedent / 'context-heads.pt'
    ref = args.antecedent / 'result.json'
    tracked = (Path(__file__), root / 'spora/research_draft_scope.py', root / 'spora/research_role_drafts.py',
               root / 'scripts/audit_spora_contextual_draft.py', root / 'scripts/audit_spora_draft_semantics.py',
               args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json', weights, ref,
               *(MODEL / name for name in FILES))
    sources = {str(file): digest(file) for file in tracked}
    reference = json.loads(ref.read_text(encoding='utf-8'))
    if reference['weights_sha256'] != sources[str(weights)]:
        raise ValueError('Operation weight hash differs from its experiment')
    saved = torch.load(weights, map_location='cpu', weights_only=True)
    expected = {Path(file).resolve(): value for file, value in saved['sources'].items()}
    if any(expected[file.resolve()] != sources[str(file)]
           for file in (args.checkpoint, args.layer22 / 'attention.pt', *(MODEL / name for name in FILES))):
        raise ValueError('Operation readout was trained on a different backbone')

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    if saved['individual_sha256'] != identity or saved['feature_depth'] != 23:
        raise ValueError('Operation head does not match this individual')
    enabled = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(enabled) != (22,):
        raise ValueError('Expected one recurrent layer at index 22')
    groups = {key: list(examples(key)) for key in TOPICS}
    sets = [{(*item['roles'], item['location']) for item in cases} for cases in groups.values()]
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
        raise ValueError('Topics leaked across partitions')
    extractor = FrozenTurnFeatures(decoder, tokenizer, depth=23, single_sequence=True)
    features = {}
    with using(enabled, 'recurrent'):
        for key, cases in groups.items():
            features[key] = encode(extractor, cases)
            print('scope features', key, len(cases), flush=True)

    width = model.config.hidden_size
    head = FactorizedDraftActions(width).eval().requires_grad_(False)
    record = saved['arms']['selected_evidence']
    head.load_state_dict(record['weights'], strict=True)
    data = features['held']
    metadata = torch.tensor([[0, 0, 0, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.float32)
    metadata = metadata.expand(len(data[0]), -1, -1)
    actions = decide(axes(head, (data[0], metadata)), record['cutoffs'], [('none', None, None, 1., 1.)] * len(data[0]))
    operations = [action[0] for action in actions]
    held = groups['held']
    choices = {'active_first': [0] * len(held), 'exact_cues': select_exact(data),
               'given_scope': data[-1].tolist()}
    artifacts = {}
    for name, lexical in (('semantic', False), ('semantic_and_cues', True)):
        torch.manual_seed(SEED)
        selector = DraftScopeScorer(2 * width)
        loss = fit(selector, features['train'], lexical=lexical)
        selector.eval().requires_grad_(False)
        dev = features['calibration']

        def rank(probability):
            predicted = predict_scope(selector, dev, probability, lexical=lexical)
            target = dev[-1].tolist()
            exact = sum(guess == want for guess, want in zip(predicted, target, strict=True))
            wrong = sum(guess < 2 and guess != want for guess, want in zip(predicted, target, strict=True))
            return exact - 2 * wrong, exact, probability

        threshold = max((.35, .45, .55, .65, .75, .85, .95), key=rank)
        choices[name] = predict_scope(selector, data, threshold, lexical=lexical)
        artifacts[name] = {'weights': selector.state_dict(), 'cutoff': threshold, 'lexical': lexical, 'loss': loss,
                           'calibration_rank': rank(threshold)}
    target = args.output / 'scope-heads.pt'
    atomic_save({'arms': artifacts, 'feature_depth': 23, 'sources': sources, 'individual_sha256': identity}, target)
    restored = torch.load(target, weights_only=True, map_location='cpu')
    for name, spec in restored['arms'].items():
        selector = DraftScopeScorer(2 * width).eval()
        selector.load_state_dict(spec['weights'], strict=True)
        if predict_scope(selector, data, spec['cutoff'], lexical=spec['lexical']) != choices[name]:
            raise ValueError('Reloaded draft scope predictions changed')
    result = {}
    for arm, choice in choices.items():
        result[arm] = {'frozen_operation': evaluate(held, choice, operations),
                       'given_operation': evaluate(held, choice, operations, oracle_operation=True)}
        print(arm, result[arm]['frozen_operation']['summary'], result[arm]['given_operation']['summary'], flush=True)

    blocked = stale_attempt()
    if identity != frozen_digest(runtime.organism, runtime.state) or any(digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError('An experiment input changed during execution')
    store_json(args.output / 'result.json', {'sizes': {key: len(cases) for key, cases in groups.items()},
               'results': result, 'cutoffs': {name: spec['cutoff'] for name, spec in artifacts.items()},
               'stale_blocked': blocked, 'sources': sources, 'weights_sha256': digest(target),
               'individual_sha256': identity, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'antecedent', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
