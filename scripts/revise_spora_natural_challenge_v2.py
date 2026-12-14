"""Create reviewed challenge v2 without changing the original v1 file."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'data/spora_natural_memory_review_v1.json'
target = ROOT / 'data/spora_natural_memory_review_v2.json'
if target.exists():
    raise FileExistsError(target)
raw = source.read_bytes()
data = json.loads(raw)
cases = {case['case_id']: case for case in data['cases']}
if len(cases) != 27:
    raise ValueError('Unexpected source case inventory')
data['version'] = '2.0'
data['revision'] = {'source_sha256': sha256(raw).hexdigest(),
                    'method': 'independent model review followed by conservative manual revision; not human dual annotation'}
data['annotation_policy']['scope'] += ' 各例相互独立，不从其他例子推断身份或背景。'
cases['NMR-01']['evidence'] = '第一句由阿岚说出，所述动作的主体是阿岚。'
explanations = {
    'NMR-02': '阿岚说自己放置过绘本，但没有排除小满在其他时间也做过相同动作。',
    'NMR-05': '画师介绍自己画背景，但对话没有排除画师也负责搭台。',
    'NMR-08': '松果转述雁宁找到画笔，未排除松果在其他时候也找到过画笔。',
    'NMR-14': '条件安排不足以确认明天最终是否制作；未来的实际结果尚未知。',
    'NMR-17': '计划和店铺条件不证明下周三最终修成，也不证明最终修不成。',
    'NMR-23': '昨天种过薄荷并不排除今天再次种植，今天的询问没有确认或排除种植。',
    'NMR-26': '青禾借出黄线不排除小麦在其他时间也有相反方向的借出。',
}
for key, reason in explanations.items():
    cases[key]['decision'] = 'unknown'
    cases[key]['evidence'] = reason
cases['NMR-06']['evidence'] = '对话没有说明木匠小青是否是两位同名者之一，也无法判断说的是哪位。'
for key, value in [('NMR-10', '不点咖啡'), ('NMR-11', '点咖啡')]:
    cases[key]['candidate_fact']['predicate'] = '本次点单选择'
    cases[key]['candidate_fact']['value'] = value
cases['NMR-10']['evidence'] = '本次点单说不喝咖啡并请求热水；不据此推断长期偏好。'
cases['NMR-11']['evidence'] = '本次明确说不喝咖啡并请求热水。'
cases['NMR-14']['candidate_fact']['predicate'] = '明天最终在屋里制作'
cases['NMR-16']['candidate_fact']['value'] = '视修伞店是否开门，打算去修伞'
cases['NMR-17']['candidate_fact']['predicate'] = '下周三最终完成'
cases['NMR-18']['candidate_fact']['predicate'] = '下个月报名'
for key in ('NMR-19', 'NMR-20'):
    cases[key]['candidate_fact']['predicate'] = '拟给对象'
cases['NMR-27']['candidate_fact']['predicate'] = '最终负责'
serialized = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
with target.open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(serialized)
print(json.dumps({'output': str(target), 'sha256': sha256(serialized.encode('utf-8')).hexdigest(),
                  'decisions': dict(Counter(c['decision'] for c in data['cases']))}, ensure_ascii=False))
