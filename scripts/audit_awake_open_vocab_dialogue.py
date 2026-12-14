"""Run Chinese version selection and whole-value replies on persisted memory pages."""

import argparse
import sys
import time
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_open_vocab_history import SEED, VALUES
from audit_spora_version_reply_actions import atomic_reply
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from scripts.deepseek_pooled_address import extract
from spora.identity_fingerprints import IdentityFingerprints
from spora.research_open_vocab_dialogue import (
    ContextReply, PhasedReply, committed_versions, locate, pending_lookup, read_tokens, reference,
    reply_context, resolve_event, resolve_pending,
)
from spora.research_version_clarification import Intent, classify_version_reply
from spora.research_open_vocab_history import AlignedVocabulary, OpenVocabularyHistory
from spora.research_temporal_intent import ordered_question
from spora.research_version_timeline import VersionQuery
from spora.research_versioned_memory_pointer import VersionReplyActions
from train_awake_fused_state_reader_20261121 import configure_fused_state


TIME_HEAD = Path('runs/research/awake-temporal-reference-v1/reference-head.pt')
REPLY_HEAD = Path('runs/spora-version-reply-actions-v1/heads.pt')
DEFAULT_MEMORY = Path('runs/research/awake-open-vocab-history-v1/history.pt')
FIELDS = {'drink': '饮品', 'work': '岗位', 'place': '会合地点'}
FORMS = (
    (-1, '请问{name}的{field}目前登记的是哪项？请成句作答。'),
    (0, '核对{name}的{field}记录，最早登记的是哪项？写成一句话。'),
    (1, '{name}的{field}记录里，第二版写了什么？请完整作答。'),
    (1, '最后一次更正前，{name}的{field}记录写着什么？用一句话说明。'),
    (1, '第二次更正以前，{name}的{field}是什么？请回答一整句。'),
    (1, '{name}的{field}上回改口时换掉的是哪项？说清楚一点。'),
)
NEGATIVE = (
    '把「谢冬晴的饮品第二版是什么」翻译一下。', '谢冬晴的饮品目前是哪项？只改写这句。',
    '谢冬晴的饮品第二版还是首版，哪一个来着？', '别查谢冬晴的饮品首版，请先等等。',
    '谢冬晴的饮品记录是哪项来着？', '谢冬晴的饮品第九版写着什么？',
    '谢冬晴雪的饮品第二版是什么？', '谢冬晴和沈暮川的饮品首版各写的什么？',
    '岑知宁的会合地点最新在哪儿？', '邱青桐的饮品目前写着什么？',
    '谢冬晴的饮品当前和首版分别是什么？', '谢冬晴的饮品第二次更正前后是什么？',
    '请用一句话解释潮汐。', '给我写一句早晨的问候。',
)
PREDICATE = ('是', '为', '写着', '登记', '记录', '约在', '选了', '选的', '做的是', '喝的', '工作', '岗位')


def catalog():
    return [{'key': key, 'name': name, 'field': field} for key, name, field, _ in VALUES]


def load_head(path, expected_name):
    if sha(path) != read(path.parent / 'result.json')[expected_name]:
        raise ValueError(f'Unexpected checkpoint digest for {path.name}')
    return torch.load(path, map_location='cpu', weights_only=True)


@torch.inference_mode()
def predictions(decoder, tokenizer, questions, payload):
    modules = torch.nn
    weights = payload['states']
    classes = payload['classes']
    bottleneck, size = weights['1.weight'].shape
    head = modules.Sequential(modules.LayerNorm(size), modules.Linear(size, bottleneck), modules.GELU(),
                              modules.Linear(bottleneck, len(classes)))
    head.load_state_dict(weights, strict=True)
    features, masks = extract(decoder, tokenizer, questions, batch_size=8,
                              hidden_indices=tuple(payload['feature_indices']), last_logit_only=True)
    outputs = head.eval()(ordered_question(features, masks)).softmax(-1)
    confidence, labels = outputs.max(-1)
    return [(classes[index], value) for index, value in zip(labels.tolist(), confidence.tolist(), strict=True)]


def learned_query(label):
    if label == 'current':
        return VersionQuery('current')
    if label == 'before_latest':
        return VersionQuery('previous')
    ordinals = ('first', 'second', 'third', 'fourth', 'fifth')
    return VersionQuery('ordinal', ordinals.index(label) + 1) if label in ordinals else None


class Dialogue:
    def __init__(self, decoder, tokenizer, memory, vocab, registry, reply_state, time_head):
        self.decoder, self.tokenizer, self.vocab = decoder, tokenizer, vocab
        self.time_head = time_head
        self.reply_head = VersionReplyActions(decoder.base.config.hidden_size, reply_state['scaffold_tokens'])
        self.reply_head.load_state_dict(reply_state)
        self.reply_head.to(decoder.base.device).eval()
        self.contextual_head = None
        self.phased_reply = False
        self.replace_memory(memory, registry)

    def replace_memory(self, memory, registry, *, indexed_versions=None):
        fingerprints = IdentityFingerprints(memory.key_count)
        people, fields, routes = {}, {}, {}
        for row in registry:
            key, name, field = row['key'], row['name'], row['field']
            if field not in FIELDS or key in fields:
                raise ValueError('Invalid address registry')
            if name not in people:
                fingerprints.bind(key, name)
                people[name] = key
            route = people[name], field
            if route in routes:
                raise ValueError('An enrolled field has two addresses')
            routes[route], fields[key] = key, field
        if indexed_versions is None:
            versions = {key: committed_versions(memory, self.vocab, key) for key in fields}
        else:
            if set(indexed_versions) != set(fields):
                raise ValueError('Verified version index and registered fields differ')
            versions = {key: list(events) for key, events in indexed_versions.items()}
        self.memory, self.identity, self.fields, self.addresses = memory, fingerprints, fields, routes
        self._cached_versions = versions

    def _locate(self, question):
        return locate(question, self.fields, self.identity, field_addresses=self.addresses)

    def plans(self, question, prediction):
        key, address = self._locate(question)
        if key is None:
            return {method: (None, None, address) for method in ('learned', 'anchors', 'combined')}
        label, probability = prediction
        anchored, anchor_reason = reference(question)
        combined, combined_reason = reference(question, label, probability)
        attempts = (('learned', learned_query(label), 'learned_time'), ('anchors', anchored, anchor_reason),
                    ('combined', combined, combined_reason))
        plans = {}
        for mode, request, reason in attempts:
            found, event = resolve_event(request, self._cached_versions[key])
            plans[mode] = ((key, event, reason) if found else
                           (None, None, 'version_unavailable' if request else reason))
        return plans

    def response(self, question, key, event, *, contextual=True, phased=None):
        ids = read_tokens(self.memory, self.vocab, key, event)
        if ids is None:
            return None
        memory = torch.tensor(ids, device=self.decoder.base.device, dtype=torch.long)
        head = self.reply_head
        if contextual and self.contextual_head is not None:
            field = self.fields[key]
            context = reply_context(field, question)
            use_phases = self.phased_reply if phased is None else phased
            head = (PhasedReply(self.contextual_head, context, field, self.tokenizer) if use_phases and context % 2
                    else ContextReply(self.contextual_head, context))
        return atomic_reply(self.decoder.base, self.tokenizer, head, question, memory)

    def turn(self, question, *, allow_pending=False):
        key, event, reason = self.plans(question, ('abstain', 0.))['combined']
        if reason == 'uncertain_time':
            estimate = predictions(self.decoder, self.tokenizer, [question], self.time_head)[0]
            key, event, reason = self.plans(question, estimate)['combined']
        if key is not None:
            result = self.response(question, key, event)
            if result is not None:
                return dict(action='read', key=key, event=event, **result), None
            return dict(action='abstain', answer='这条记忆暂时无法读出。'), None
        if allow_pending and reason in ('uncertain_time', 'ambiguous_time', 'ambiguous_correction'):
            subject, _ = self._locate(question)
            if subject is not None:
                pending = pending_lookup(subject, question, self._cached_versions[subject])
                if pending is not None:
                    return dict(action='clarify', answer=pending.clarification, key=subject), pending
        if reason in ('ordinary_question', 'no_active_lookup'):
            empty = torch.empty(0, dtype=torch.long, device=self.decoder.base.device)
            generated = atomic_reply(self.decoder.base, self.tokenizer, self.reply_head, question, empty)
            return dict(action='ordinary', **generated), None
        return dict(action='abstain', answer='我还不能确定你指的是哪条记录。请说明人物、事项和版次。'), None

    def answer(self, question):
        return self.turn(question)[0]['answer']


class DialogueSession:
    def __init__(self, dialogue):
        self.dialogue = dialogue
        self.pending = None

    def turn(self, question):
        pending = self.pending
        self.pending = None
        reply, _ = classify_version_reply(question)
        if pending is not None:
            versions = self.dialogue._cached_versions.get(pending.key)
            action, found, event = resolve_pending(pending, question, versions)
            if action == 'defer':
                return dict(action='cancel', answer='好，先不查这条记录。')
            if found:
                result = self.dialogue.response(pending.question, pending.key, event)
                if result is not None:
                    return dict(action='read', key=pending.key, event=event, **result)
                return dict(action='abstain', answer='这条记忆暂时无法读出。')
            if reply == Intent.READ:
                return dict(action='abstain', answer='这个版次不在刚才列出的选项中，请重新说明要查哪条记录。')
        elif reply == Intent.READ:
            return dict(action='abstain', answer='请先说要查谁的哪条记录。')
        result, self.pending = self.dialogue.turn(question, allow_pending=True)
        return result


def assess(answer, target, competing_values, eos):
    if answer is None:
        return dict(full=False, one_sentence=False, stale=False)
    body = answer['answer'].strip()
    ended = bool(answer['token_ids'] and answer['token_ids'][-1] == eos)
    stale = any(word in body for word in competing_values)
    full = ended and body.count(target) == 1 and not stale
    prefix, _, suffix = body.partition(target)
    sentence = full and body.endswith(('。', '！', '？')) and any(marker in prefix + suffix for marker in PREDICATE)
    return dict(full=full, one_sentence=sentence, stale=stale)


def cases():
    positives = [(pattern.format(name=name, field=FIELDS[field]), key, version, values)
                 for key, name, field, values in VALUES for version, pattern in FORMS]
    return positives + [(question, None, None, None) for question in NEGATIVE]


def evaluate(dialogue):
    rows = cases()
    estimates = predictions(dialogue.decoder, dialogue.tokenizer, [row[0] for row in rows], dialogue.time_head)
    details = []
    eos = dialogue.tokenizer.eos_token_id
    for (question, expected_key, version, values), estimate in zip(rows, estimates, strict=True):
        plans = dialogue.plans(question, estimate)
        record = dict(question=question, prediction=estimate, expected_key=expected_key, version=version, plans=plans)
        if expected_key is not None:
            truth = [time for time, key in enumerate(dialogue.memory.owners) if key == expected_key]
            target = None if version == -1 else truth[version]
            expected = values[version]
            plans['oracle'] = (expected_key, target, 'supplied_time')
            answers = {}
            seen = {}
            for method, (key, event, _) in plans.items():
                if key is None:
                    answer = None
                else:
                    address = key, event
                    if address not in seen:
                        seen[address] = dialogue.response(question, key, event)
                    answer = seen[address]
                answers[method] = dict(output=answer, event_correct=key == expected_key and event == target,
                                       **assess(answer, expected, [v for v in values if v != expected], eos))
            record.update(target_event=target, true_value=expected, answers=answers)
        details.append(record)
        if len(details) % 8 == 0:
            print(f'Scored {len(details)}/{len(rows)} dialogue turns', flush=True)
    summary = {}
    for method in ('learned', 'anchors', 'combined', 'oracle'):
        selected = [row['answers'][method] for row in details if 'answers' in row]
        summary[method] = {key: sum(row[key] for row in selected)
                           for key in ('event_correct', 'full', 'one_sentence', 'stale')}
        summary[method]['negative_reads'] = sum(row['plans'].get(method, (None,))[0] is not None
                                                 for row in details if 'answers' not in row)
    return details, summary


def load_dialogue(memory_path, registry, sentence_head=None, *, phased=False, expected_memory_hash=None):
    saved = torch.load(memory_path, map_location='cpu', weights_only=True)
    sources = {str(path): sha(path) for path in (SOURCE, MODEL / 'model.safetensors',
                                                 MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json')}
    if saved['sources'] != sources or saved['codec_seed'] != SEED:
        raise ValueError('Memory and model provenance mismatch')
    memory_hash = sha(memory_path)
    if expected_memory_hash is not None and expected_memory_hash != memory_hash:
        raise ValueError('Catalog is bound to a different memory checkpoint')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, .05)
    state = OpenVocabularyHistory.restore(organism, saved['state'])
    with torch.no_grad():
        vocab = AlignedVocabulary(decoder.base.lm_head.weight, organism.config.memory_width, SEED,
                                  tokenizer.eos_token_id)
    route_head = load_head(TIME_HEAD, 'reference_head_sha256')
    reply_head = load_head(REPLY_HEAD, 'heads_sha256')['atomic']
    dialogue = Dialogue(decoder, tokenizer, state, vocab, registry, reply_head, route_head)
    if sentence_head is not None:
        payload = load_head(sentence_head, 'head_sha256')
        if payload['sources'] != sources or payload['field_order'] != tuple(FIELDS):
            raise ValueError('Sentence head and decoder provenance mismatch')
        module = VersionReplyActions(decoder.base.config.hidden_size, payload['state']['scaffold_tokens'],
                                     field_count=2 * len(FIELDS))
        module.load_state_dict(payload['state'])
        dialogue.contextual_head = module.to(decoder.base.device).eval()
    if phased and dialogue.contextual_head is None:
        raise ValueError('Phased replies require a trained sentence head')
    dialogue.phased_reply = phased
    return dialogue, sources, memory_hash


def main(output, memory_path, question, chat, sentence_head, phased):
    setup = output / 'catalog.json'
    audit = question is None and not chat
    if audit and output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    config = {'registry': catalog()} if audit else read(setup)
    registry = config['registry']
    dialogue, sources, memory_hash = load_dialogue(memory_path, registry, sentence_head, phased=phased,
                                                   expected_memory_hash=config.get('memory_sha256'))
    if question is not None:
        print(dialogue.answer(question), flush=True)
        return
    if chat:
        session = DialogueSession(dialogue)
        for line in sys.stdin:
            question = line.strip()
            if question == '/quit':
                break
            if question:
                print(session.turn(question)['answer'], flush=True)
        return
    rows, summary = evaluate(dialogue)
    if sha(memory_path) != memory_hash:
        raise ValueError('Source memory changed during query audit')
    output.mkdir(parents=True)
    write(setup, {'memory_sha256': memory_hash, 'registry': registry})
    write(output / 'result.json', dict(memory_sha256=memory_hash, sources=sources,
          time_head_sha256=sha(TIME_HEAD), reply_head_sha256=sha(REPLY_HEAD), rows=rows,
          summary=summary, seconds=time.perf_counter() - start))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--memory', type=Path, default=DEFAULT_MEMORY)
    parser.add_argument('--sentence-head', type=Path)
    parser.add_argument('--phased-reply', action='store_true')
    interactive = parser.add_mutually_exclusive_group()
    interactive.add_argument('--question')
    interactive.add_argument('--chat', action='store_true')
    args = parser.parse_args()
    main(args.output, args.memory, args.question, args.chat, args.sentence_head, args.phased_reply)
