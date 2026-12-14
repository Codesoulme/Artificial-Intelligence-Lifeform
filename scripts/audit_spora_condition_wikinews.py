"""Find source-checkable condition events in a fixed Chinese Wikinews dump."""

import argparse
import bz2
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from scripts.sample_zhwikibooks_dump import file_digest, plain_text


EXPECTED_SHA1 = 'f37cbb301e6bb965f8dd70eb3afdd628c370deab'
CUES = {
    'approval': re.compile(r'獲批|获批|獲准|获准|核准|批准|通過審批|通过审批|准許|准许'),
    'denial': re.compile(r'駁回|驳回|未獲批准|未获批准|不予批准|拒絕.{0,9}申請|拒绝.{0,9}申请'),
    'retraction': re.compile(r'撤銷|撤销|撤回|撤回.{0,9}批准|作廢|作废|收回.{0,6}許可|收回.{0,6}许可|註銷|注销'),
    'recheck': re.compile(r'重新審核|重新审核|重新審查|重新审查|尚未.{0,6}獲准|尚未.{0,6}获准|'
                          r'待審批|待审批|仍待.{0,6}審核|仍待.{0,6}审核|尚待審|尚待审|'
                          r'仍在審查|仍在审查|正在審核|正在审核|尚未確認|尚未确认|尚待批准|等待批[准準]'),
}
TOPIC = re.compile(r'圖書館|图书馆|博物館|博物馆|美術館|美术馆|展覽|展览|藝術|艺术|學校|学校|教育|公園|公园|文化|出版|大學|大学|劇院|剧院')
SENTENCES = re.compile(r'[^。！？!?]+[。！？!?]?')
EXCLUDE = re.compile(r'軍|军|武器|特警|槍|枪|恐怖|毒品|殺|杀|戰|战|爆炸|疫苗|病毒')


def scan(source):
    counts = Counter()
    grouped = {key: {} for key in CUES}
    ns = None
    with bz2.open(source, 'rb') as stream:
        for _, page in ET.iterparse(stream, events=('end',)):
            if not page.tag.endswith('}page'):
                continue
            if ns is None:
                ns = page.tag.split('}')[0] + '}'
            title = page.findtext(ns + 'title') or ''
            revision = page.find(ns + 'revision')
            if page.findtext(ns + 'ns') != '0' or page.find(ns + 'redirect') is not None or revision is None:
                page.clear()
                continue
            counts['articles'] += 1
            raw = revision.findtext(ns + 'text') or ''
            if not (TOPIC.search(title) or TOPIC.search(raw)) or not any(cue.search(raw) for cue in CUES.values()):
                page.clear()
                continue
            text = plain_text(raw)
            if not text or len(text) > 20000:
                page.clear()
                continue
            rev = revision.findtext(ns + 'id')
            for match in SENTENCES.finditer(text):
                excerpt = match[0].strip()
                if len(excerpt) < 21 or len(excerpt) > 171 or EXCLUDE.search(title + excerpt):
                    continue
                if not TOPIC.search(title + excerpt):
                    continue
                for name, cue in CUES.items():
                    if not cue.search(excerpt) or excerpt in grouped[name]:
                        continue
                    grouped[name][excerpt] = {
                        'title': title, 'revision': rev, 'timestamp': revision.findtext(ns + 'timestamp'),
                        'url': f'https://zh.wikinews.org/w/index.php?oldid={rev}', 'text': excerpt,
                        'text_sha256': sha256(excerpt.encode('utf-8')).hexdigest(),
                    }
            page.clear()
    return dict(counts), {
        key: {'count': len(rows), 'samples': sorted(rows.values(),
                                                   key=lambda row: row['text_sha256'])[:28]}
        for key, rows in grouped.items()
    }


def main(source, output):
    if file_digest(source, 'sha1') != EXPECTED_SHA1:
        raise ValueError('Unexpected Chinese Wikinews archive')
    counts, inventory = scan(source)
    result = {'source_sha1': EXPECTED_SHA1, 'source_sha256': file_digest(source, 'sha256'),
              'counts': counts, 'candidate_groups': inventory}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(counts, {name: item['count'] for name, item in inventory.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
