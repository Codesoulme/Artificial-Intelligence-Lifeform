"""Train a field- and format-conditioned sentence head over paged memory."""

import argparse
import time
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_open_vocab_dialogue import Dialogue, FIELDS, REPLY_HEAD, assess, load_head
from audit_awake_open_vocab_history import SEED, VALUES
from audit_spora_versioned_memory_generation import frozen_features
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.research_open_vocab_dialogue import reply_context
from spora.research_open_vocab_history import AlignedVocabulary, OpenVocabularyHistory
from spora.research_versioned_memory_pointer import VersionReplyActions
from train_awake_fused_state_reader_20261121 import configure_fused_state


TRAIN_NAMES = ('邵家恒', '白亦莹', '陈余声', '蒋敏禾')
TRAINING = {
    'drink': (('柚蜜苏打', '冻柠花茶', '暖杏豆饮', '芫荽盐水'),
              ('登记的饮品是', '这份记录写的是', '饮品栏填的是')),
    'work': (('石刻观察员', '训练馆布置师', '夜班调度员', '设备维修工'),
             ('登记的工作岗位是', '这项职业是', '记录里的职务是')),
    'place': (('墨池廊下', '浮云河转角', '莲叶茶棚', '唐街白墙院'),
              ('登记的会合地点是', '这条记录约在', '记录中的地点是')),
}
SHORT_FORMS = ('{name}的{field}首选是什么？只报名称。', '查一下{name}的{field}值，只写名称。',
               '想看{name}的{field}是哪项，答名称即可。')
FULL_FORMS = ('登记档案里{name}的{field}是哪项？麻烦说成一整句话。',
              '说说{name}的{field}记了什么，写一句有谓语的话。',
              '我想确认档案里{name}的{field}，请用一句陈述表达。')
HELD_FORMS = (
    (-1, False, '请问{name}的{field}现行值是什么？麻烦用陈述句说明。'),
    (1, False, '第二次更正前，{name}的{field}是怎么登记的？答复写完整些。'),
    (0, True, '{name}的{field}首版记了什么？只写名称。'),
)


def train_rows(tokenizer):
    rows, contexts = [], []

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    for field, (values, stems) in TRAINING.items():
        for index, name in enumerate(TRAIN_NAMES):
            for templates, full in ((SHORT_FORMS, False), (FULL_FORMS, True)):
                for j, template in enumerate(templates):
                    question = template.format(name=name, field=FIELDS[field])
                    value = values[(index + j) % len(values)]
                    stem, ending = (stems[j], '。') if full else ('', '')
                    prefix, span = encode(stem), encode(value)
                    tail = [*encode(ending), tokenizer.eos_token_id]
                    if tokenizer.decode(prefix + span + tail[:-1]) != stem + value + ending:
                        raise ValueError('Training response tokens do not reconstruct their text')
                    actions = [*(('text', token) for token in prefix),
                               *(('copy', slot) for slot in range(len(span))),
                               *(('text', token) for token in tail)]
                    rows.append((question, prefix + span + tail, actions, len(span)))
                    context = reply_context(field, question)
                    if bool(context % 2) != full:
                        raise ValueError('Training format and context disagree')
                    contexts.append(context)
    return rows, contexts


def fit(decoder, tokenizer, rows, contexts):
    features, sizes = frozen_features(decoder.base, tokenizer, rows)
    features = features.clone()
    scaffold = sorted({token for _, _, actions, _ in rows for kind, token in actions if kind == 'text'})
    text_ids = {token: offset + 1 for offset, token in enumerate(scaffold)}
    targets, cursor = [], 0
    for (_, _, actions, _), context, count in zip(rows, contexts, sizes, strict=True):
        copied = False
        for offset, (kind, value) in enumerate(actions):
            if kind == 'text':
                targets.append((cursor + offset, int(copied), context, text_ids[value]))
            elif value == 0:
                targets.append((cursor + offset, int(copied), context, 0))
                copied = True
        cursor += count
    batches = torch.tensor(targets, dtype=torch.long)
    torch.manual_seed(SEED)
    head = VersionReplyActions(decoder.base.config.hidden_size, scaffold, field_count=2 * len(FIELDS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    generator = torch.Generator().manual_seed(SEED + 3)
    for step in range(240):
        index, copied, context, target = batches[torch.randperm(len(batches), generator=generator)[:64]].T
        logits = head(features[index], copied, field_ids=context.unsqueeze(-1))
        loss = torch.nn.functional.cross_entropy(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, 119, 239):
            print('Sentence head step', step + 1, float(loss.detach()), flush=True)
    return head.eval().to(decoder.base.device)


def evaluate(dialogue, examples):
    rows = []
    eos = dialogue.tokenizer.eos_token_id
    for key, name, field, facts in VALUES:
        addresses = [i for i, owner in enumerate(dialogue.memory.owners) if owner == key]
        for version, short, form in examples:
            text = form.format(name=name, field=FIELDS[field])
            actual_key, event, reason = dialogue.plans(text, ('abstain', 0.))['combined']
            truth = None if version == -1 else addresses[version]
            if (actual_key, event) != (key, truth):
                raise ValueError(f'The held request did not select the same intended address: {reason}')
            expected = facts[version]
            modes = {}
            for mode in ('previous', 'conditioned'):
                answer = dialogue.response(text, key, event, contextual=mode == 'conditioned')
                scored = assess(answer, expected, [v for v in facts if v != expected], eos)
                if short:
                    exact_format = bool(scored['full'] and answer['answer'].rstrip('。') == expected)
                else:
                    exact_format = scored['one_sentence']
                modes[mode] = dict(answer=answer, exact_format=exact_format, **scored)
            rows.append(dict(key=key, field=field, text=text, expected=expected, short=short, event=event, modes=modes))
        print('Compared sentence responses for entity', key, flush=True)
    summary = {mode: {key: sum(row['modes'][mode][key] for row in rows)
                       for key in ('full', 'exact_format', 'one_sentence', 'stale')}
               for mode in ('previous', 'conditioned')}
    return rows, summary


def main(output, memory_path, catalog_path):
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    saved = torch.load(memory_path, map_location='cpu', weights_only=True)
    catalog = read(catalog_path)
    sources = {str(path): sha(path) for path in (SOURCE, MODEL / 'model.safetensors',
                                                 MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json')}
    if saved['sources'] != sources or sha(memory_path) != catalog['memory_sha256']:
        raise ValueError('Incompatible memory inputs')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, .05)
    memory = OpenVocabularyHistory.restore(organism, saved['state'])
    with torch.no_grad():
        vocab = AlignedVocabulary(decoder.base.lm_head.weight, organism.config.memory_width, saved['codec_seed'],
                                  tokenizer.eos_token_id)
    reply_state = load_head(REPLY_HEAD, 'heads_sha256')['atomic']
    dialogue = Dialogue(decoder, tokenizer, memory, vocab, catalog['registry'], reply_state, None)
    training, contexts = train_rows(tokenizer)
    dialogue.contextual_head = fit(decoder, tokenizer, training, contexts)
    rows, summary = evaluate(dialogue, HELD_FORMS)
    output.mkdir(parents=True)
    path = output / 'head.pt'
    atomic_save({'sources': sources, 'field_order': tuple(FIELDS),
                 'state': {k: v.detach().cpu() for k, v in dialogue.contextual_head.state_dict().items()}}, path)
    write(output / 'result.json', dict(head_sha256=sha(path), sources=sources, train_rows=len(training), rows=rows,
          summary=summary, memory_sha256=catalog['memory_sha256'], seconds=time.perf_counter() - start))
    print('Sentence comparison', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--memory', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.memory, args.catalog)
