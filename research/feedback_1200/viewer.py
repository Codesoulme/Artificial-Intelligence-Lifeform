"""Generate a self-contained comparison of fixed-probe responses across teaching inputs."""
import argparse
import json
from pathlib import Path
from contrast import inspect
from measure import read, top


def payload(root):
    result = inspect(root)
    for key, values in result.items():
        batch, train, cue = key.split('-')
        cases = [c for i in (0,8) for c in read(root/f'{batch}-{train}-96-{cue}-{i}/trace.json.gz')['samples']]
        for row in values['rows']:
            y, j = row['receipt'], row['probe']
            row['before'] = cases[0]['baseline'][j]
            row['after'] = [c['branches'][y]['scores'][j] for c in cases]
            assert list(map(top,row['after'])) == list(row['answers'])
    return result


PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA T1200 · 教的是哪道题</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:960px;padding:30px 20px 60px;color:#173431;background:#f7f7f2;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif}header,.group,nav,.notes{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;font-weight:600;color:#235e55;font-size:14px}h1{margin:20px 0 6px;font-size:clamp(24px,4vw,34px)}h2{font-size:18px;margin:0 0 8px}p{margin:6px 0 14px}button,select{font:inherit;padding:7px 10px;background:white;border:1px solid #a8c0b7;color:#18463e;border-radius:8px;cursor:pointer}button:hover,button:focus-visible,button[aria-pressed=true]{outline:3px solid #194c45;outline-offset:1px}section{margin:18px 0;padding:18px;background:white;border:1px solid #d5dfd7;border-radius:14px}.group{margin:12px 0}.group label{display:grid;font-size:14px;gap:4px}#matrix{display:grid;grid-template-columns:auto repeat(4,1fr);align-items:center;gap:9px;margin-top:14px;text-align:center}#matrix button{font-size:22px;font-weight:700;padding:6px 0;min-height:55px}#matrix small{display:block;font-weight:500;font-size:12px}.right{background:#d6eee5;border-color:#8ebab0}.wrong{background:#fae7d8;color:#883e1a;border-color:#d9aa8b}.unknown{background:#edf1f2;color:#3e5652}.notes,footer{color:#526963;font-size:14px}.scores{font-variant-numeric:tabular-nums;font-size:15px;display:grid;grid-template-columns:auto repeat(4,1fr);gap:8px;text-align:right}.scores span:first-child{text-align:left}.wide{overflow-x:auto}.scores{min-width:445px}#note{padding:10px 14px;background:#eef6f1;border-radius:8px}footer{border-top:1px solid #c5d5ce;padding-top:12px}@media(max-width:520px){body{padding:15px 10px}section{padding:12px}#matrix{gap:7px}button,select{font-size:14px}}
</style>
<header><span>SPORA CORE　/　T1200</span><span>单条反馈 · 本地存档</span></header>
<h1>同样的回执，教的是哪道题？</h1>
<p>固定考题和反馈类别。下面每格是一个独立个体，它只学过行、列指定的那道题。数字是随后对固定考题给出的答案。点格子查看四类分数。</p>
<nav><button id="hint">看相关与无关题</button><button id="exception">看唯一一次换答</button></nav>
<section><div class="group"><label>训练底座<select id="model"></select></label><label>题目提示<select id="cue"></select></label><label>反馈类别<select id="receipt"></select></label><label>固定考题<select id="probe"></select></label></div>
<h2 id="title"></h2><p id="note"></p><div id="matrix"></div>
<p class="notes">行是教学题的第一属性，列是第二属性，均用 0 至 3 表示。✓ 表示答案符合已知条件，× 表示与条件冲突，问号表示证据不足。非同轴题只知道不能复述该回执。</p></section>
<section><h2 id="detail"></h2><p id="reason"></p><div class="wide"><div id="values" class="scores"></div></div></section>
<footer id="foot"></footer>
<script>
const data=__DATA__, el=k=>document.getElementById(k), node=(tag,t)=>{const n=document.createElement(tag);n.textContent=t;return n};
const q=i=>`(${Math.floor(i/4)}, ${i%4})`, top=z=>z.indexOf(Math.max(...z));
let pick=10;
function fill(k,items){for(const [v,t] of items){const o=node('option',t);o.value=v;el(k).append(o)}el(k).onchange=draw}
fill('model',[['b0-multi','首批 · 多任务'],['b1-multi','复验 · 多任务'],['b0-single','首批 · 单任务'],['b1-single','复验 · 单任务']]);
fill('cue',[[33,'隐藏轴'],[34,'第一属性'],[35,'第二属性']]);fill('receipt',[0,1,2,3].map(i=>[i,i]));fill('probe',Array.from({length:16},(_,i)=>[i,q(i)]));
function jump(cue,y,j){el('model').value='b1-multi';el('cue').value=String(cue);el('receipt').value=String(y);el('probe').value=String(j);pick=j;draw()}
function draw(){const group=data[el('model').value+'-'+el('cue').value],y=+el('receipt').value,j=+el('probe').value,c=+el('cue').value;
const r=group.rows[y*16+j], hit=i=>c===33?i===j:c===34?Math.floor(i/4)===Math.floor(j/4):i%4===j%4;
el('title').textContent=`固定考题 ${q(j)}　反馈 ${y}　未写入时答 ${top(r.before)}`;
el('note').textContent=`改变教学题，得到 ${r.scoreTypes} 组不同分数、${r.types} 种最终答案。这个底座与提示下，64 组对比中有 ${group.changed} 组换答。`;
const g=el('matrix');g.replaceChildren();for(const label of ['行 / 列',0,1,2,3])g.append(node('span',label));
for(let i=0;i<16;i++){if(i%4===0)g.append(node('span',Math.floor(i/4)));const a=r.answers[i], known=hit(i),bad=known?a!==y:c!==33&&a===y;
const b=node('button',String(a));b.className=bad?'wrong':known?'right':'unknown';b.append(node('small',(i===j?'同题':known?'相关':c===33?'未知':'无关')+' '+(bad?'×':known?'✓':'?')));b.setAttribute('aria-pressed',i===pick);b.setAttribute('aria-label',`教 ${q(i)}，答 ${a}`);b.onclick=()=>{pick=i;draw()};g.append(b)}
el('detail').textContent=`教 ${q(pick)} → ${y}，考 ${q(j)}，模型答 ${r.answers[pick]}`;
el('reason').textContent=hit(pick)?'两题有相同的已知答案。':c===33?'只有这一条回执，无法确定考题的类别。':`两题的关键属性不同，考题不能答 ${y}。另外三类中哪一个正确仍未知。`;
const z=el('values');z.replaceChildren();for(const v of ['类别',0,1,2,3])z.append(node('span',v));for(const [name,s] of [['写入前',r.before],['写入后',r.after[pick]]]){z.append(node('span',name));for(const v of s)z.append(node('span',v.toFixed(6)))}
}
el('hint').onclick=()=>jump(34,0,10);el('exception').onclick=()=>jump(33,2,10);
const counts=Object.values(data);el('foot').textContent=`事后检查 · ${counts.length*64} 组中有 ${counts.reduce((s,g)=>s+g.changed,0)} 组随教学题换答。四种回执属于互斥的假设世界。每次只写一次，未把其他世界的反馈交给该个体。`;
el('hint').onclick();
</script></html>'''


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'results')
    cli.add_argument('--out', type=Path, default=Path('SPORA-1200.html'))
    args = cli.parse_args()
    data = json.dumps(payload(args.results), allow_nan=False, separators=(',',':')).replace('<',r'\u003c')
    with args.out.open('x', encoding='utf8', newline='\n') as f:
        f.write(PAGE.replace('__DATA__', data))
    print(args.out.resolve())
