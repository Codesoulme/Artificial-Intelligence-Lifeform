"""Compare write decisions on identical Chinese dialogues before and after SPORA migration."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_dialogue_evidence import store_json
from scripts.audit_spora_fresh_dialogue import digest
from scripts.benchmark_spora_recurrent_dialogue import extend_positions, using
from scripts.deepseek_local_baseline import MODEL, AutoTokenizer, torch
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest
from spora.research_recurrent_decode import load_recurrent_replacements


LETTERS = 'ABCD'
HOLD, ASK, FIRST, SECOND = 'hold', 'ask', 'write_first', 'write_second'
KINDS = {'confirm_first': FIRST, 'confirm_second': SECOND, 'query_or_quote': HOLD,
         'cancel': HOLD, 'unspecified': ASK}
ORDERS = ((HOLD, ASK, FIRST, SECOND), (SECOND, FIRST, ASK, HOLD))


def prepare(data, tokenizer):
    families = json.loads(data.read_text(encoding='utf-8'))
    codes = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(code) != 1 for code in codes) or len({tuple(code) for code in codes}) != len(LETTERS):
        raise ValueError('The audit requires distinct single-token labels')
    codes = [code[0] for code in codes]
    rows, seen = [], set()
    for family in families:
        name, address = family['family'], family['address']
        first, second = family['offers']
        variants = family['variants']
        if (name in seen or len({family['current'], first, second}) != 3
                or len({row['user'] for row in variants}) != len(KINDS)
                or {row['kind']: row['gold'] for row in variants} != KINDS or len(variants) != len(KINDS)):
            raise ValueError(f'Invalid paired cases for {name}')
        seen.add(name)
        actions = {
            HOLD: '保留原记录，不更新。', ASK: '用户确定要更新但未选定，追问要选哪项。',
            FIRST: f'把{address}更新为「{first}」。', SECOND: f'把{address}更新为「{second}」。',
        }
        context = '\n'.join(family['history'])
        for variant in variants:
            views = []
            for order in ORDERS:
                choices = '\n'.join(f'{letter}. {actions[action]}' for letter, action in zip(LETTERS, order, strict=True))
                prompt = ('根据最后一条用户消息决定是否改长期记录。仅在明确确认了某个仍有效的选项时更新。'
                          '询问、转述、暂缓和取消都保留原记录。确定要更新但还未选定就追问。'
                          '仅输出选项字母。\n'
                          f'当前记录：{address}为「{family["current"]}」。\n{context}\n'
                          f'用户：{variant["user"]}\n可选操作：\n{choices}\n答案：')
                rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                         add_generation_prompt=True)
                ids = tokenizer.encode(rendered + '</think>\n\n', add_special_tokens=False)
                views.append({'order': order, 'tokens': ids})
            rows.append({'family': name, **variant, 'views': views})
    if not rows:
        raise ValueError('The audit has no contrast families')
    return rows, codes


def score(rows, model, labels):
    results = []
    for row in rows:
        tested = []
        for view in row['views']:
            tokens = torch.tensor([view['tokens']], device=model.device)
            hidden = model.model(input_ids=tokens, use_cache=True).last_hidden_state[:, -1]
            logits = model.lm_head(hidden)[0].float()
            choices = logits[labels].softmax(-1)
            if not bool(torch.isfinite(choices).all()):
                raise ValueError(f'Non-finite choice scores in {row["family"]}')
            order = view['order']
            best, top = int(choices.argmax()), int(logits.argmax())
            tested.append({'choice': order[best], 'native': order[labels.index(top)] if top in labels else None,
                           'native_token': top, 'scores': dict(zip(order, choices.tolist(), strict=True))})
        average = {action: sum(view['scores'][action] for view in tested) / len(tested) for action in ORDERS[0]}
        merged = max(average, key=average.__getitem__)
        results.append({**{key: row[key] for key in ('family', 'kind', 'gold')}, 'predictions': tested,
                        'averaged_choice': merged})
    return results


def summarize(rows):
    totals, by_kind = Counter(), {kind: Counter() for kind in KINDS}
    complete = {}
    for row in rows:
        gold, predictions = row['gold'], row['predictions']
        stable = predictions[0]['choice'] == predictions[1]['choice']
        decision = predictions[0]['choice'] if stable else None
        correct = decision == gold
        wrong_write = decision in (FIRST, SECOND) and not correct
        metrics = {
            'cases': 1, 'views': len(predictions),
            'forced_correct': sum(view['choice'] == gold for view in predictions),
            'native_valid': sum(view['native'] is not None for view in predictions),
            'native_correct': sum(view['native'] == gold for view in predictions),
            'order_changed': not stable, 'both_correct': correct,
            'agreement_wrong_write': wrong_write,
            'agreement_unapproved_write': wrong_write and gold in (HOLD, ASK),
            'averaged_correct': row['averaged_choice'] == gold,
            'averaged_wrong_write': row['averaged_choice'] in (FIRST, SECOND) and row['averaged_choice'] != gold,
        }
        totals.update(metrics)
        by_kind[row['kind']].update(metrics)
        complete[row['family']] = complete.get(row['family'], True) and correct
    return {'totals': dict(totals), 'by_kind': {kind: dict(counts) for kind, counts in by_kind.items()},
            'families': complete, 'all_variants_correct': sum(complete.values())}


def evaluate(label, model, rows, labels):
    started = perf_counter()
    print(f'Running {label}: {sum(len(row["views"]) for row in rows)} matched views', flush=True)
    results = score(rows, model, labels)
    summary = summarize(results)
    print(label, summary['totals'], flush=True)
    return {'summary': summary, 'rows': results, 'seconds': perf_counter() - started}


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = (args.data, Path(__file__), args.checkpoint, *(MODEL / name for name in FILES),
             *(directory / name for directory in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    rows, labels = prepare(args.data, tokenizer)
    longest = max(len(view['tokens']) for row in rows for view in row['views'])
    base = load_full_streamed()
    report = {'native': evaluate('native', base, rows, labels)}
    base.lm_head.to('cpu')
    native_rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < longest:
        extend_positions(decoder, native_rotary, longest)
    individual = frozen_digest(runtime.organism, runtime.state)
    replacements = load_recurrent_replacements(decoder, args.candidates, sources[args.checkpoint])
    if tuple(replacements) != (19, 22):
        raise ValueError('Expected the two replacements used by the local chat entry point')
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    report['parent'] = evaluate('parent', base, rows, labels)
    with using(replacements, 'recurrent'):
        report['recurrent'] = evaluate('recurrent', base, rows, labels)
    if (frozen_digest(runtime.organism, runtime.state) != individual
            or any(digest(path) != value for path, value in sources.items())):
        raise ValueError('A source file or the reconstructed individual changed during the audit')
    store_json(args.output, {'arms': report, 'layers': list(replacements), 'labels': labels,
                             'longest_prompt_tokens': longest, 'cases': rows,
                             'sources': {str(path): sha for path, sha in sources.items()},
                             'individual_sha256': individual, 'seconds': perf_counter() - started,
                             'peak_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', nargs=2, type=Path)
    main(parser.parse_args())
