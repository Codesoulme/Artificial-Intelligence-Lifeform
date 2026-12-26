"""Build a standalone, read-only viewer of the 32 gradient checks."""
import json
from pathlib import Path
from analyze import STORE,read,KEYS,analyze


def render(root):
    s=analyze(root);rows=[]
    for key in KEYS:
        for layer in ('2','4'):
            group=key+'-m'+layer;g=s['groups'][group]
            for r,item in zip(read(root,key)['trials'],g['batch'],strict=True):
                q=r['layers'][layer]
                rows.append(dict(group=group,item=item,ratio=g['ratio'],passed=g['passed'],checks=q['checks'],
                                 source=r['rows'][0][0],negative=r['rows'][1][0],query=r['rows'][0][1]))
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SPORA · T1208 值向量梯度</title><style>
body{max-width:960px;margin:auto;padding:4vw;background:#f5f6f3;color:#152f32;font:16px/1.65 system-ui,sans-serif}small,b{color:#00685d}h1{font-size:clamp(24px,4vw,38px);line-height:1.25}h2{font-size:19px;margin:24px 0 4px}select,button{border:1px solid #799894;color:inherit;background:white;padding:9px;border-radius:6px;font:inherit;max-width:100%}button{cursor:pointer}main{background:white;padding:2vw;border-radius:12px;margin-top:12px;overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #dfe6e3}td:first-child,th:first-child{text-align:left}p{max-width:50em}footer{color:#46615f;padding:16px 0}</style>
<small>SPORA　 /　T1208　 /　离线训练诊断</small><h1>新题的损失能传回写入目标吗？</h1>
<p>固定同一组参数，分别把回执向量当常量和可求导的变量。两次给出的分数相同。下面核对两次反传相减后，剩余的信号能否由任务损失独立解释。</p>
<label>查看 <select id="pick"></select></label> <button id="prev">上一条</button> <button id="next">下一条</button>
<main><b id="group"></b><p id="lesson"></p><table><thead><tr><th>重建梯度范数</th><th>新增梯度范数</th><th>两者余弦</th><th>单、双精度增量差</th></tr></thead><tbody id="summary"></tbody></table>
<h2>同一方向的两种测量</h2><table><thead><tr><th>方向</th><th>求导对象</th><th>反向传播</th><th>中心差分</th><th>绝对差</th></tr></thead><tbody id="checks"></tbody></table></main>
<footer>每组按四种回执合并判定。要求增量范数至少 10⁻⁷，相对重建项至少 10⁻⁵。余弦为负表示两个梯度方向有冲突。此页不训练模型，也没有测量新题正确率。</footer>
<script>
const rows=DATA,el=k=>document.getElementById(k),pick=el('pick'),fmt=x=>x===null?'无定义':x.toExponential(5);
function add(name,values){const tr=document.createElement('tr'); for(const value of values){const td=document.createElement('td');td.textContent=value;tr.append(td)}el(name).append(tr)}
rows.forEach((v,i)=>pick.append(new Option(`${v.group}　回执 ${v.item.receipt}　步骤 ${v.item.step}`,String(i))));
function show(i){i=(i+rows.length)%rows.length;pick.value=String(i);const v=rows[i],r=v.item;
 el('group').textContent=`${v.group}　四种回执合并比值 ${fmt(v.ratio)}　${v.passed?'达标':'未达标'}`;
 el('lesson').textContent=`采用回执的教学 (${v.source})，排除回执的教学 (${v.negative})。两次均问 (${v.query})。`;
 el('summary').replaceChildren();add('summary',[r.base,r.added,r.cosine,r.singleGap].map(fmt));el('checks').replaceChildren();
 v.checks.forEach((c,j)=>c.analytic.forEach((a,k)=>add('checks',[j?'固定随机':'沿增量',['固定目标 · 总损失','重算目标 · 总损失','重算目标 · 任务项'][k],fmt(a),fmt(c.estimate[k]),fmt(Math.abs(a-c.estimate[k]))])))}
pick.onchange=()=>show(+pick.value);el('prev').onclick=()=>show(+pick.value-1);el('next').onclick=()=>show(+pick.value+1);show(0)
</script></html>'''.replace('DATA',json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    with Path('SPORA-1208.html').open('xb') as file:file.write(render(STORE).encode())
