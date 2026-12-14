"""Prepare one screened Wikipedia shard with article-level heldout isolation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import unicodedata
import gzip

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_p28_prose import HeldIndex, file_hash, load_old_held, normalized

SOURCE = ROOT / 'runs/wikipedia-chinese-audit-v1'
OUTPUT = ROOT / 'runs/wikipedia-chinese-data-v5'
BASE = ROOT / 'runs/conversation-data-v5'
SHARD = SOURCE / 'zhwiki_01_of_10.txt.gz'
TOKENIZER_PATH = BASE / 'tokenizer.json'
REVISION = 'a5ef07b8bcb8ada92058083b72dfb71c8033ef4b'
ARTIFACT = re.compile(r'<[^>]*>|\[https?://|\{\{|\}\}|\[\[|\]\]|\ufffd|\\[a-zA-Z]+')
STRUCTURE = re.compile(r'==|(?:^|\s)(?:Category:|category:|分类:|分類:|參見|参见|外部链接|外部連結|参考资料|參考資料|引用|注释|注釋)(?:\s|$)|(?:^|\s)[*#;]{1,2}\s')
IDENTIFIER = re.compile(r'(?<!\d)1[3-9]\d{9}(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}')
EMPTY_PAREN = re.compile(r'[（(\[【][\s]*[）)\]】]')
SENSITIVE = re.compile(r'地址|电话|電話|手机|手機|身份证|身分證|住在|父母|父亲|父親|母亲|母親|家人|患有|疾病|医院|醫院|出生于|出生於|逝世|死亡')
BAD_PUNCT = re.compile(r'^[，。；：、]|[，；：、]{2,}|[。！？][，；：、]|[（(][，。；：、]')


def article_rows():
    with gzip.open(SHARD, 'rt', encoding='utf-8') as stream:
        while title := stream.readline():
            body = stream.readline()
            separator = stream.readline()
            if not body or not separator or separator.strip():
                raise ValueError('Malformed three-line article archive')
            yield title.strip(), body.strip()


def segment_reason(title, body):
    if not title:
        return 'length'
    lead = re.split(r'\s*==[^=]{1,100}==\s*', body, maxsplit=1)[0]
    lead = re.split(r'\s(?:Category|category|分类|分類):', lead, maxsplit=1)[0].strip()
    if len(lead) > 1200:
        endings = [match.end() for match in re.finditer(r'[。！？]', lead) if match.end() <= 1200]
        lead = lead[:max(endings)] if endings else ''
    if len(lead) < 90 or len(lead) > 1200:
        return 'length'
    if ARTIFACT.search(lead) or STRUCTURE.search(lead):
        return 'markup_or_section'
    if EMPTY_PAREN.search(lead):
        return 'empty_parentheses'
    if SENSITIVE.search(lead):
        return 'sensitive_cue'
    if BAD_PUNCT.search(lead):
        return 'punctuation_anomaly'
    if IDENTIFIER.search(lead):
        return 'possible_identifier'
    if len(re.findall(r'[\u4e00-\u9fff]', lead)) / max(1, len(lead)) < 0.68:
        return 'low_cjk_ratio'
    if len(re.findall(r'[。！？]', lead)) < 2:
        return 'not_prose'
    if len(re.findall(r'\d', lead)) / max(1, len(lead)) > 0.055:
        return 'numeric_dense'
    if re.search(r'(.)\1{3,}|(.{2,16})\2{3,}', lead):
        return 'repetition'
    return lead


def split_for(title):
    bucket = int(hashlib.sha256(normalized(title).encode()).hexdigest()[:8], 16) % 1000
    return 'test' if bucket < 100 else 'development' if bucket < 200 else 'train'


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if file_hash(SHARD) != '031ec272b63a486d6e40ee16bd3efa287858f532b2991cbdfab7110265394942':
        raise ValueError('Pinned shard hash mismatch')
    base_manifest = json.loads((BASE / 'manifest.json').read_text('utf-8'))
    if file_hash(TOKENIZER_PATH) != base_manifest['files']['tokenizer.json']:
        raise ValueError('Base tokenizer mismatch')
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    held, held_evidence = load_old_held()
    OUTPUT.mkdir(parents=True)
    for name in ('tokenizer.json', 'dialogue-train.jsonl', 'dialogue-development.jsonl',
                 'dialogue-test.jsonl', 'dialogue-train-tokens.jsonl',
                 'dialogue-development-tokens.jsonl', 'dialogue-test-tokens.jsonl', 'focus-tokens.json'):
        shutil.copyfile(BASE / name, OUTPUT / name)
    streams = {split: (OUTPUT / f'pretrain-{split}.jsonl').open('x', encoding='utf-8')
               for split in ('train', 'development', 'test')}
    binaries = {split: (OUTPUT / f'pretrain-{split}.bin').open('xb')
                for split in ('train', 'development', 'test')}
    stats = Counter()
    seen = set()
    try:
        for article_index, (title, body) in enumerate(article_rows()):
            stats['articles_scanned'] += 1
            segment = segment_reason(title, body)
            if segment is None:
                stats['rejected_candidate'] += 1
                continue
            if isinstance(segment, str) and segment in ('length','markup_or_section','possible_identifier','low_cjk_ratio','not_prose','numeric_dense','repetition','empty_parentheses','sensitive_cue','punctuation_anomaly'):
                stats['rejected_' + segment] += 1
                continue
            text = unicodedata.normalize('NFC', segment)
            reason = held.reason(text)
            if reason:
                stats['rejected_' + reason] += 1
                continue
            key = hashlib.sha256(normalized(text).encode()).hexdigest()
            if key in seen:
                stats['rejected_duplicate'] += 1
                continue
            seen.add(key)
            group = hashlib.sha256(normalized(title).encode()).hexdigest()
            split = split_for(title)
            tokens = [tokenizer.token_to_id('<|bos|>')] + tokenizer.encode(text).ids + [tokenizer.token_to_id('<|eos|>')]
            if len(tokens) > 512:
                stats['rejected_token_length'] += 1
                continue
            row = dict(text=text, title=title, article_index=article_index, group=group,
                       sha256=key, source='Wikimedia Chinese Wikipedia', split=split)
            streams[split].write(json.dumps(row, ensure_ascii=False) + '\n')
            np.asarray(tokens, dtype=np.uint16).tofile(binaries[split])
            stats[split + '_articles'] += 1
            stats[split + '_tokens'] += len(tokens)
    finally:
        for stream in streams.values():
            stream.close()
        for stream in binaries.values():
            stream.close()
    for split in ('train', 'development', 'test'):
        if stats[split + '_articles'] == 0:
            raise ValueError('Empty split: ' + split)
    result = dict(status='prepared_pending_content_review', ready_for_training=False,
                  repository='ffatty/plaintext-wikipedia-full-chinese', revision=REVISION,
                  source_shard='zhwiki_01_of_10.txt.gz', source_shard_sha256=file_hash(SHARD),
                  license='CC BY-SA 4.0 for Wikipedia content; retain attribution and share-alike obligations.',
                  tokenizer_sha256=file_hash(TOKENIZER_PATH), base_manifest_sha256=file_hash(BASE / 'manifest.json'),
                  heldout_evidence=held_evidence, stats=dict(stats),
                  split='Article title hash; 80/10/10 train/development/test buckets. No article group crosses splits.',
                  limitations=['This shard contains mixed simplified/traditional Chinese and encyclopedic prose.',
                               'Mechanical filtering cannot certify factual accuracy, copyright status of each contribution, or privacy absence.',
                               'Old-held comparison uses exact/leading and finite sampled shingles, not semantic duplicate detection.',
                               'CC BY-SA terms apply; distribution and derived material must follow attribution/share-alike requirements.'],
                  files={path.name: file_hash(path) for path in OUTPUT.iterdir() if path.is_file()})
    (OUTPUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=result['status'], stats=result['stats']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
