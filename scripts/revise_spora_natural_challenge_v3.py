"""Apply independent review to v2 while preserving earlier challenge versions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source, target = (root / 'data/spora_natural_memory_review_v2.json',
                  root / 'data/spora_natural_memory_review_v3.json')
if target.exists():
    raise FileExistsError(target)
raw = source.read_bytes()
data = json.loads(raw)
cases = {case['case_id']: case for case in data['cases']}
data['version'] = '3.0'
data['revision'] = {'source_sha256': sha256(raw).hexdigest(),
                    'method': 'second independent model review and manual revision; no human dual annotation'}
data['annotation_policy']['scope'] += ' 未来结果只能依据观察时已有对话判断，既未被确认也未被排除时记 unknown。'
for case_id, value in [('NMR-10', '不喝咖啡'), ('NMR-11', '要喝咖啡')]:
    cases[case_id]['candidate_fact']['predicate'] = '此次表示'
    cases[case_id]['candidate_fact']['value'] = value
cases['NMR-10']['evidence'] = '本次明确表示不喝咖啡；不推断长期偏好。'
cases['NMR-11']['evidence'] = '本次明确表示不喝咖啡，与候选中的要喝咖啡矛盾。'
cases['NMR-16']['candidate_fact']['value'] = '视修伞店是否开门，去修伞'
cases['NMR-17']['candidate_fact'] = {'subject': '禾苗计划拿去修的伞', 'predicate': '最终修好',
                                     'value': '修好', 'time': '下周三'}
cases['NMR-27']['evidence'] = '截至观察时打印负责人未定，之后可能由阿岑负责，也可能由他人负责。'
serialized = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
with target.open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(serialized)
print(json.dumps({'output': str(target), 'sha256': sha256(serialized.encode('utf-8')).hexdigest(),
                  'decisions': dict(Counter(c['decision'] for c in data['cases']))}, ensure_ascii=False))
