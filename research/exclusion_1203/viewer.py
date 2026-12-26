"""Offline per-pair replay derived directly from the measured branches."""
import argparse
from pathlib import Path
import json
from evaluate import evaluate,read,joint,METHODS


def label(q):return f'({q[0]-16}, {q[1]-24})'


def payload(root):
    records=[]
    for batch in evaluate(root):
        seed=batch['seed']
        for cue,pair in batch['results'].items():
            streams={}
            for m in METHODS:
                archive=read(root/f'{seed}-{m}-c{cue}/trace.json.gz')
                streams[m]={(tuple(r['question']),r['receipt']):r for a in archive['batches'] for r in a['rows']}
            for i,r in enumerate(pair['full']['cases']):
                q=r['query'];y=r['receipt'];support=r['supports']
                item=dict(seed=seed,cue=int(cue),q=label(q),y=y,held=r['held'],supports=list(map(label,support)),rows=[])
                for m in METHODS:
                    a=pair[m]['cases'][i];vectors=[]
                    for s,field in zip(support,('related','other'),strict=True):
                        branch=streams[m][tuple(s),y];v=branch['after'][branch['queries'].index(q)]
                        assert v.index(max(v))==a[field];vectors.append(v)
                    item['rows'].append(dict(before=a['frozen'],answers=[a['related'],a['other']],
                                             wrong=a['wrong'],ok=joint(a),scores=vectors))
                records.append(item)
    assert len(records)==256
    return records


PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA · 单次反馈实验</title>
<style>
*{box-sizing:border-box}body{max-width:940px;margin:auto;background:#f6f5ef;color:#203a34;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;padding:28px 18px}header{display:flex;justify-content:space-between;color:#1c6655;font-weight:650;font-size:14px}h1{font-size:clamp(24px,4vw,32px);margin:12px 0}h2{font-size:20px;margin:8px 0}section{background:white;border:1px solid #dcdfd5;border-radius:14px;padding:18px;margin:16px 0}p{margin:5px 0 12px}nav{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button,select{cursor:pointer;font:inherit;color:inherit;background:#fff;border:1px solid #b8c9c0;padding:7px 11px;border-radius:8px}button:hover,button:focus-visible,select:focus-visible{outline:2px solid #1b6658}label{display:grid;gap:4px;font-size:14px}#headline,.context{padding:12px 16px;background:#e6f1ec;border-radius:8px;font-weight:600}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:center;white-space:nowrap}td,th{padding:10px 12px;border-bottom:1px solid #e2e7e3}th,footer,small{font-size:14px}td:first-child{text-align:left}.ok{background:#e5f4e8;color:#12674f}.bad{background:#fff0e8;color:#8b3c1b}summary{cursor:pointer;font-weight:600}pre{overflow:auto;font-size:14px}details,footer{margin-top:16px}footer,small{color:#486356}#counter{font-variant-numeric:tabular-nums}
</style>
<header><span>SPORA CORE　/　T1203b</span><span>探索性复验</span></header>
<h1>只知道哪个答案错了，能学会多少？</h1>
<p>两组学习的经历相同。遇到无法唯一作答的反例时，完整组学习模拟器给出的具体答案，排除组只学习排除一种类别。每组都由四层模型独立作答。</p>
<p id="headline"></p>
<section><nav><label>初始权重<select id="seed"><option>282000</option><option>283000</option></select></label><label>决定类别的属性<select id="cue"><option value="34">第一属性</option><option value="35">第二属性</option></select></label><label>考题范围<select id="held"><option value="yes">留出考题</option><option value="no">参与训练计分</option></select></label><label>考题和回执<select id="pick"></select></label></nav>
<h2 id="title"></h2><p class="context" id="rule"></p><p id="summary"></p>
<div class="scroll"><table><thead><tr><th>训练方式</th><th>不写入</th><th>相关时答</th><th>无关时答</th><th>两边满足</th><th>提示错误时两答</th></tr></thead><tbody id="result"></tbody></table></div>
<small>✓ 代表符合已知条件。无关时只能排除一种类别，无法确认剩余三类中的正确答案。</small>
<details><summary>查看写入后四类原始分数</summary><pre id="scores"></pre></details></section>
<nav><button id="back">上一对</button><span id="counter"></span><button id="next">下一对</button><button id="different">看两组回答不同的题</button></nav>
<footer>留出只指该提示下没有作为离线训练目标的考题。所有教学题和测试题的配对都未教过。错误提示列在教学与作答时同时交换提示，坐标和回执不变。原检验因第二批起点梯度差不足而停止，本页使用修订后的起点检查。</footer>
<script>
const data=__DATA__,get=k=>document.getElementById(k),names=['完整监督','排除监督'];let group=[];
const held=data.filter(x=>x.held),count=(arr,i)=>arr.filter(x=>x.rows[i].ok).length;
get('headline').textContent=`留出考题的 ${held.length} 对经历中，完整组同时满足 ${count(held,0)} 对，排除组 ${count(held,1)} 对。`;
function show(){const i=+get('pick').value,r=group[i];get('title').textContent=`考题 ${r.q}　回执 ${r.y}`;
get('rule').textContent=`教 ${r.supports[0]}，应该答 ${r.y}。教 ${r.supports[1]}，应该排除 ${r.y}。`;
get('summary').textContent=`当前范围共 ${group.length} 对，完整组满足 ${count(group,0)} 对，排除组 ${count(group,1)} 对。`;
get('counter').textContent=`${i+1} / ${group.length}`;get('result').replaceChildren();let scores=[];
r.rows.forEach((a,j)=>{let tr=document.createElement('tr');const [u,v]=a.answers;[names[j],a.before,u,v,a.ok?'是':'否',a.wrong.join(' / ')].forEach((item,k)=>{const cell=document.createElement('td');cell.textContent=String(item);if(k>=2&&k<=4){const ok=[u===r.y,v!==r.y,a.ok][k-2];cell.className=ok?'ok':'bad';if(k<4)cell.textContent+=ok?' ✓':' ×'}tr.append(cell)});get('result').append(tr);
a.scores.forEach((v,k)=>scores.push(names[j]+(k?' 无关　':' 相关　')+v.map(z=>z.toFixed(6)).join('  ')))});get('scores').textContent=['按类别 0、1、2、3 排列',...scores].join('\\n')}
function filter(){group=data.filter(r=>r.seed==get('seed').value&&r.cue==get('cue').value&&r.held===(get('held').value==='yes'));get('pick').replaceChildren();group.forEach((r,i)=>get('pick').append(new Option(`${r.q} · ${r.y}`,String(i))));get('pick').value='0';show()}
for(let k of ['seed','cue','held'])get(k).onchange=filter;get('pick').onchange=show;
for(let [k,d] of [['back',-1],['next',1]])get(k).onclick=()=>{get('pick').value=String((+get('pick').value+d+group.length)%group.length);show()};
const diff=held.find(r=>String(r.rows[0].answers)!==String(r.rows[1].answers));get('different').hidden=!diff;
if(diff)get('different').onclick=()=>{get('seed').value=String(diff.seed);get('cue').value=String(diff.cue);get('held').value='yes';filter();get('pick').value=String(group.indexOf(diff));show()};filter();
</script></html>'''


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('SPORA-1203.html'))
    cli.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    args=cli.parse_args();body=PAGE.replace('__DATA__',json.dumps(payload(args.results),allow_nan=False,separators=(',',':')))
    with args.out.open('x',encoding='utf8',newline='\n') as f:f.write(body)
    print(args.out.resolve())
