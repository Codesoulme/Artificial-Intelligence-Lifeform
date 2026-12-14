"""Evaluate projected language values in current and historical SPORA matrices."""

import argparse
import time
from pathlib import Path

from audit_awake_latent_event_reader import generate, model_inputs, prompt
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.memory_output import MemorySequenceLogitsProcessor
from spora.research_open_vocab_history import AlignedVocabulary, OpenVocabularyHistory
from train_awake_fused_state_reader_20261121 import configure_fused_state


SEED = 29147
SLOTS = 12
FIELDS = {
    'drink': '饮品偏好的登记值是什么？只给出登记名称。',
    'work': '工作岗位的登记值是什么？只给出登记名称。',
    'place': '会合地点的登记值是什么？只给出登记名称。',
}
VALUES = (
    (6, '谢冬晴', 'drink', ('姜蜜薄荷饮', '冷泡白桃玄米茶', '茉莉橙花露')),
    (14, '沈暮川', 'drink', ('桑葚桂圆饮', '无糖荔枝玄米茶', '龙眼米露')),
    (23, '岑知宁', 'work', ('检票员', '藻类样本分类员', '钟表验收技师')),
    (35, '季远桥', 'work', ('码头测距员', '古地图描摹修复师', '弦乐调音师')),
    (46, '孟岚秋', 'place', ('西渠木廊', '芦花坡旧信号房', '浮石棚')),
    (56, '尤清禾', 'place', ('望桥亭', '青苔街气象观测站', '石竹驿馆')),
)


def token_ids(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids or any(token in tokenizer.all_special_ids for token in ids):
        raise ValueError('Expected non-special fact tokens')
    return ids


def write_history(memory, vocab, tokenizer):
    target_keys = {key for key, *_ in VALUES}
    noise_keys = [key for key in range(memory.key_count - 1) if key not in target_keys]

    def observe(key, value):
        memory.write(key, vocab.encode(token_ids(tokenizer, value), SLOTS))

    for version, boundary in enumerate((0, 24, memory.time_count + 5)):
        while len(memory.owners) < boundary:
            position = len(memory.owners)
            observe(noise_keys[position % len(noise_keys)], f'荷塘备份卷{position + 7}')
        for key, _, _, values in VALUES:
            observe(key, values[version])
    while len(memory.owners) < memory.time_count + 25:
        position = len(memory.owners)
        observe(noise_keys[position % len(noise_keys)], f'井巷晨间表{position + 6}')


def scores_to_latent(scores, eos, embedding):
    best_scores, best_ids = scores.topk(4, dim=-1)
    best = best_ids[:, 0].tolist()
    if eos not in best or best.index(eos) == 0:
        return None, best
    end = best.index(eos)
    weights = (best_scores[:end] / .04).softmax(dim=-1)
    embeddings = embedding(best_ids[:end]).float()
    latent = (weights.unsqueeze(-1) * embeddings).sum(1).unsqueeze(0)
    return latent, best[:end + 1]


def copy_answer(decoder, tokenizer, question, scores, scale):
    ids, offset = prompt(tokenizer, question)
    inputs = model_inputs(decoder, tokenizer, ids, offset)
    processor = MemorySequenceLogitsProcessor(scores * (2. * scale), len(ids))
    out = decoder.generate(**inputs, logits_processor=[processor], use_cache=True, do_sample=False,
                           temperature=None, top_p=None, eos_token_id=tokenizer.eos_token_id,
                           pad_token_id=tokenizer.pad_token_id, max_new_tokens=SLOTS)
    emitted = out[0, len(ids):].tolist()
    return emitted, tokenizer.decode(emitted, skip_special_tokens=True).strip()


@torch.inference_mode()
def evaluate(decoder, tokenizer, memory, vocab):
    results = []
    embedding = decoder.base.get_input_embeddings()
    for key, name, relation, values in VALUES:
        question = name + '的' + FIELDS[relation]
        plain = generate(decoder, tokenizer, question)
        events = [time for time, owner in enumerate(memory.owners) if owner == key]
        if len(events) != len(values):
            raise ValueError('Incorrect number of events for the entity')
        for version, event in enumerate([*events, None]):
            value = values[min(version, len(values) - 1)]
            targets = token_ids(tokenizer, value) + [tokenizer.eos_token_id]
            vectors = memory.read(key, event)
            if vectors is None:
                raise ValueError('Expected the selected event to be available')
            scores = vocab.scores(vectors)
            latent, recovered = scores_to_latent(scores, vocab.eos, embedding)
            competitor = [word for word in values if word != value]
            alternatives = (('off', plain), ('latent', generate(decoder, tokenizer, question, latent)),
                            ('copy', copy_answer(decoder, tokenizer, question, scores, vocab.scale)))
            conditions = {method: {'tokens': toks, 'answer': answer, 'strict': toks == targets,
                           'contains': value in answer and not any(word in answer for word in competitor),
                           'stale': any(word in answer for word in competitor)}
                          for method, (toks, answer) in alternatives}
            results.append({'key': key, 'relation': relation, 'question': question, 'version': version,
                            'event': event, 'value': value, 'token_count': len(targets) - 1,
                            'recovered_exact': recovered == targets, 'conditions': conditions})
        print(f'Scored four versions for entity key {key}', flush=True)
    unused = next(key for key in range(memory.key_count) if key not in memory.owners)
    known = VALUES[0][0]
    first = next(time for time, owner in enumerate(memory.owners) if owner == known)
    negatives = {'unused_current': memory.read(unused) is None,
                 'wrong_event_owner': memory.read(unused, first) is None,
                 'future_event': memory.read(known, len(memory.owners)) is None}
    if not all(negatives.values()):
        raise ValueError('An unavailable address was read')
    summary = {condition: {metric: sum(row['conditions'][condition][metric] for row in results)
                           for metric in ('strict', 'contains', 'stale')}
               for condition in ('off', 'latent', 'copy')}
    for condition in summary:
        grouping = [[r for r in results if r['key'] == key] for key, *_ in VALUES]
        summary[condition]['all_recorded_versions'] = sum(all(r['conditions'][condition]['strict'] for r in group)
                                                           for group in grouping)
    return results, summary, negatives


def main(output, replay):
    result_path = output / ('reload.json' if replay else 'result.json')
    if result_path.exists() or (not replay and output.exists()):
        raise FileExistsError(output)
    started = time.perf_counter()
    fingerprints = {str(path): sha(path) for path in (SOURCE, MODEL / 'model.safetensors',
                                                      MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json')}
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    configure_fused_state(decoder, originals, .05)
    with torch.no_grad():
        vocab = AlignedVocabulary(decoder.base.lm_head.weight, organism.config.memory_width, SEED,
                                  tokenizer.eos_token_id)
    checkpoint = output / 'history.pt'
    if not replay:
        memory = OpenVocabularyHistory(organism, SLOTS)
        write_history(memory, vocab, tokenizer)
        output.mkdir(parents=True)
        atomic_save({'sources': fingerprints, 'codec_seed': SEED, 'state': memory.snapshot()}, checkpoint)
        del memory
    previous = read(output / 'result.json') if replay else None
    if replay and sha(checkpoint) != previous['history_sha256']:
        raise ValueError('Memory checkpoint digest mismatch')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['sources'] != fingerprints or saved['codec_seed'] != SEED:
        raise ValueError('Memory representation source mismatch')
    memory = OpenVocabularyHistory.restore(organism, saved['state'])
    torch.cuda.reset_peak_memory_stats()
    rows, metrics, negatives = evaluate(decoder, tokenizer, memory, vocab)
    if replay and (previous['rows'] != rows or previous['summary'] != metrics or previous['negatives'] != negatives):
        raise ValueError('Reopened history produced different results')
    write(result_path, dict(sources=fingerprints, history_sha256=sha(checkpoint),
          history_bytes=checkpoint.stat().st_size, cursor=len(memory.owners), pages=len(memory.pages),
          evidence_exact=sum(r['recovered_exact'] for r in rows), negatives=negatives, summary=metrics, rows=rows,
          seconds=time.perf_counter() - started, peak_bytes=torch.cuda.max_memory_allocated(), replay=replay))
    print('Results', metrics, 'evidence', sum(r['recovered_exact'] for r in rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    main(args.output, args.replay)
