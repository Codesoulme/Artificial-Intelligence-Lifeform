"""Test whether archived tensors preserve the roles of Chinese memory values."""

import argparse
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_fast_weight_lexical_write import SOURCE as WRITER_SOURCE, compress_dimension, lexical_write
from scripts.audit_spora_versioned_memory_generation import read_versions
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, AutoTokenizer, frozen_digest, load_full_streamed, load_integrated_runtime, sha,
)
from scripts.deepseek_spora_ttt_joint_writer_reader_pilot import fact_cache
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.integrated_open_base import SPORAGatedFeedForward
from spora.language_training import atomic_save
from spora.pretrained_attention import SPORAResidualBlock
from spora.research_ttt_ntp import LowRankFastWeight
from spora.research_version_store import MemoryAddress, VersionStore


SEED = 90713
DAY = date(2026, 10, 2)
WIDTH = 128
ROLES = ('display', 'return_site', 'recorder', 'editor', 'material', 'storage')
PAIRS = (('display', 'return_site'), ('recorder', 'editor'), ('material', 'storage'))
WORDS = {
    'display': ('陈列提示牌', '展示牌面向观众', '把导览牌立起来'),
    'return_site': ('归还提示牌', '展毕后交还牌子', '撤场时把牌送回去'),
    'recorder': ('负责录音', '采集现场声音', '录下主持人的发言'),
    'editor': ('负责剪辑', '剪掉片头杂音', '把开场录音剪成成片'),
    'material': ('制作标签用料', '裁成新书吊签', '给书名牌选制作材料'),
    'storage': ('存放未登记书', '暂收待编目的书册', '把还未入账的书集中放置'),
}
PLACES = ('石亭', '北楼', '松台', '老仓', '竹廊', '南厅', '东门', '西库', '鹭桥', '纸鸢台', '秋色楼', '春坪')
PEOPLE = ('安宁', '罗辰', '关雪', '钱柏', '宋乔', '余川', '夏禾', '周谦', '顾岚', '唐蔚', '葛默', '季扬')
MATERIALS = ('卡纸', '木签', '棉纸', '麻布', '白纸', '竹片', '铜箔', '牛皮纸', '黄纸', '石纹纸', '软木片', '瓦楞纸')


def examples():
    rows = []
    groups = (('place', PLACES, PLACES), ('person', PEOPLE, PEOPLE), ('distinct', MATERIALS, PLACES))
    for family, (group, first, second) in enumerate(groups):
        for i, (left, right) in enumerate(zip(first, second, strict=True)):
            split = 'train' if i < 6 else ('calibration' if i < 8 else 'held')
            for side, (role, value) in enumerate(zip(PAIRS[family], (left, right), strict=True)):
                earlier, middle, later = WORDS[role]
                if split == 'train':
                    forms = (('before', f'交班记录，{earlier}这一栏填「{value}」。'),
                             ('after', f'交班记录填的是「{value}」。这项用于{earlier}。'))
                elif split == 'calibration':
                    forms = (('before', f'核对一下，{middle}这一项对应「{value}」。'),
                             ('after', f'核对一下，这一项填「{value}」。说明里写着要{middle}。'))
                else:
                    forms = (('before', f'听我再确认一遍，这回要{later}，那栏最终就定「{value}」。'),
                             ('after', f'听我再确认一遍，那栏最终就定「{value}」。这回的用法是{later}。'))
                for cue, sentence in forms:
                    rows.append(dict(group=group, index=i, role=role, family=family, side=side, split=split,
                                     cue=cue, value=value, sentence=sentence))
    return rows


def writer_site(model, index):
    layer = model.model.layers[index]
    block = getattr(layer, 'layer', layer)
    if isinstance(block, SPORAResidualBlock):
        block = block.base
    mlp = block.mlp
    down = mlp.down if isinstance(mlp, SPORAGatedFeedForward) else getattr(mlp, 'down_proj', None)
    if not isinstance(down, nn.Linear):
        raise ValueError('Expected a linear lexical write site')
    return down


@torch.inference_mode()
def capture_archive(model, tokenizer, output, rows, writer, binding):
    layer = writer['layers'][0]
    down = writer_site(model, layer)
    wrappers = {layer: SimpleNamespace(base=down)}
    embedding = model.get_input_embeddings().weight.detach()
    value_columns = compress_dimension(embedding.shape[-1]).to(model.device)
    key_columns = compress_dimension(down.in_features).to(model.device)
    codebook = F.normalize(embedding.index_select(1, value_columns).float(), dim=-1)
    archive, terminals = output / 'versions.sqlite', output / 'terminal-keys.pt'
    vectors, references = [], []
    for index, row in enumerate(rows):
        result = fact_cache(model, tokenizer, wrappers, row['sentence'], row['value'], decoder_only=True,
                            include_terminal=True)
        if not 1 <= len(result['positions']) <= 4:
            raise ValueError(f'Unsupported lexical value width: {row["value"]}')
        key = result['keys'][layer].index_select(1, key_columns)
        value = F.normalize(result['value_embeddings'].index_select(1, value_columns), dim=-1)
        tail = result['terminal_keys'][layer].index_select(0, key_columns)
        delta = lexical_write(LowRankFastWeight(key[:0], value[:0]), key, value,
                              eta=writer['eta'], ridge=writer['ridge'])
        vectors.append(F.normalize(tail, dim=-1).cpu())
        references.append(LowRankFastWeight(delta.keys.cpu(), delta.values.cpu()))
        if (index + 1) % 24 == 0:
            print(f'Captured {index + 1}/{len(rows)} records', flush=True)
    with VersionStore(archive, binding, create=True) as store:
        numbers = [store.append(f'event-{i}', MemoryAddress(f'record-{i}', 'value'), DAY, DAY, state)
                   for i, state in enumerate(references)]
    atomic_save(torch.stack(vectors), terminals)
    size, snapshot = terminals.stat().st_size, torch.load(terminals, map_location='cpu', weights_only=True)
    if snapshot.shape != (len(rows), WIDTH):
        raise ValueError('The reloaded extra evidence has the wrong shape')
    archive_sha = sha(archive)
    key_rows, value_rows = [], []
    with VersionStore(archive, binding) as store:
        for row, number, expected in zip(rows, numbers, references, strict=True):
            state = store.read(number)
            if not (torch.equal(state.keys, expected.keys) and torch.equal(state.values, expected.values)):
                raise ValueError('The record did not survive a file reopen')
            recovered = read_versions({'record': [(state.keys, state.values)]}, codebook)['record'][0]
            if tokenizer.decode(recovered.tolist()) != row['value']:
                raise ValueError('Decoded lexical value differs from the original event')
            row['record'] = number
            key_rows.append(F.normalize(state.keys.mean(0), dim=-1))
            value_rows.append(F.normalize(codebook[recovered].mean(0), dim=-1).cpu())
    if sha(archive) != archive_sha:
        raise ValueError('The readback changed the archive')
    return {'key': torch.stack(key_rows), 'decoded_value': torch.stack(value_rows), 'terminal': snapshot}, size, layer


def evaluate(features, rows):
    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    y = torch.tensor([ROLES.index(row['role']) for row in rows], dtype=torch.long)
    outputs = {}
    for name, source in features.items():
        x = source.clone() * WIDTH ** .5
        torch.manual_seed(SEED)
        head = nn.Linear(x.shape[-1], len(ROLES), bias=False)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.015, weight_decay=.04)
        for _ in range(180):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x[train]), y[train])
            loss.backward()
            optimizer.step()
        scores = head(x).detach()
        details = []
        for row, score in zip(rows, scores, strict=True):
            pair = [ROLES.index(role) for role in PAIRS[row['family']]]
            options = score[pair]
            best = int(options.argmax())
            details.append(dict(predicted=PAIRS[row['family']][best], correct=best == row['side'],
                                absolute_margin=float((options[0] - options[1]).abs()),
                                pair_margin=float(options[row['side']] - options[1 - row['side']]),
                                global_correct=int(score.argmax()) == ROLES.index(row['role'])))
        calibration = [item for row, item in zip(rows, details, strict=True) if row['split'] == 'calibration']
        threshold = max((item['absolute_margin'] for item in calibration if not item['correct']), default=0.)
        counts, identity = {}, {}
        for row, item in zip(rows, details, strict=True):
            if row['split'] == 'train':
                continue
            accepted = item['absolute_margin'] > threshold
            group = '/'.join((row['split'], row['group'], row['cue']))
            counts.setdefault(group, Counter()).update(total=1, correct=item['correct'],
                global_correct=item['global_correct'], accepted=accepted,
                accepted_wrong=accepted and not item['correct'])
            key = group, row['index']
            identity[key] = identity.get(key, True) and item['correct']
        for (group, _), correct in identity.items():
            counts[group].update(pair_total=1, pair_correct=correct)
        outputs[name] = dict(counts=counts, predictions=details, threshold=threshold, final_loss=float(loss.detach()))
        outputs[name]['weights'] = {key: val.detach().cpu() for key, val in head.state_dict().items()}
    return outputs


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    torch.set_num_threads(2)
    writer_source = Path(__file__).with_name('deepseek_spora_ttt_joint_writer_reader_pilot.py')
    protected = {path: sha(path) for path in (Path(__file__), writer_source, args.checkpoint, WRITER_SOURCE / 'adapters.pt',
                                             *(MODEL / name for name in FILES))}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    rows = examples()
    if any(row['sentence'].count(row['value']) != 1 for row in rows):
        raise ValueError('Expected a single value span per event')
    model = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    runtime.decoder.eval().requires_grad_(False)
    individual = frozen_digest(runtime.organism, runtime.state)
    writer_path = WRITER_SOURCE / 'adapters.pt'
    writer = torch.load(writer_path, map_location='cpu', weights_only=True)
    binding = sha256(json.dumps((individual, protected[writer_path], protected[args.checkpoint],
                                 protected[Path(__file__)])).encode()).hexdigest()
    torch.cuda.reset_peak_memory_stats()
    captured, sidecar_bytes, layer = capture_archive(model, tokenizer, args.output, rows, writer, binding)
    peak = torch.cuda.max_memory_allocated()
    feature = {'value': captured['decoded_value'], 'write_key': captured['key'], 'terminal': captured['terminal']}
    distances = {}
    ids = {(row['group'], row['index'], row['cue'], row['side']): i for i, row in enumerate(rows)}
    for i, row in enumerate(rows):
        if row['split'] == 'held' and row['group'] != 'distinct' and row['side'] == 0:
            other = ids[row['group'], row['index'], row['cue'], 1]
            distances.setdefault(row['cue'], []).append({name: float((matrix[i] - matrix[other]).abs().max())
                                                        for name, matrix in feature.items()})
    if any(row['value'] and other['value'] == row['value'] and other['split'] != row['split']
           for row in rows for other in rows):
        raise ValueError('A value occurs in two partitions')
    feature['key_plus_value'] = torch.cat((feature['write_key'], feature['value']), dim=-1)
    results = evaluate(feature, rows)
    for name, result in results.items():
        path = args.output / f'{name}.pt'
        atomic_save(result.pop('weights'), path)
        result['head_sha256'] = sha(path)
        print(name, {group: count for group, count in result['counts'].items() if group.startswith('held')}, flush=True)
    if (individual != frozen_digest(runtime.organism, runtime.state)
            or any(sha(path) != digest for path, digest in protected.items())):
        raise ValueError('The original individual or a protected source changed')
    store_json(args.output / 'result.json', dict(arms=results, records=rows, layer=layer, distances=distances,
               terminal_bytes=sidecar_bytes, peak_bytes=peak, individual_sha256=individual,
               archive_sha256=sha(args.output / 'versions.sqlite'), terminal_sha256=sha(args.output / 'terminal-keys.pt'),
               sources={str(path): digest for path, digest in protected.items()}, seconds=perf_counter() - start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
