"""Inspect the nine native outputs of each intervention offline."""
from pathlib import Path
import argparse,json
from analyze import evaluate,read,effects,top,val,DATA,PREV


def payload(root):
    report=evaluate(root);old={r['seed']:r for r in read(PREV/'score.json')};all_cases={}
    for key in report:
        seed,m,c=key.split('-');reference=old[int(seed)]['results'][c[1:]][m]['cases']
        records={}
        for start in (0,4):
            for r in read(root/f'{key}-p{start}/layers.json.gz')['rows']:
                records[tuple(r['query']),r['receipt']]=r
        cases=[]
        for base in reference:
            r=records[tuple(base['query']),base['receipt']];y=r['receipt']
            scores={k:dict(answer=top(v),margin=val(v,y),raw=v) for k,v in r['scores'].items()}
            cases.append(dict(q=r['query'],supports=r['supports'],y=y,held=base['held'],scores=scores,effect=effects(r)))
        assert len(cases)==64
        all_cases[key]=cases
    return all_cases


PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA · 分层交换实验</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:25px 16px 55px;max-width:900px;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif;color:#162f38;background:#f3f6f6}header,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;color:#1f5c6d;font-weight:650;font-size:14px}h1{font-size:clamp(24px,4vw,32px);margin:13px 0 5px}h2{font-size:20px;margin:5px 0 12px}p{margin:5px 0 14px}section{padding:18px;border-radius:14px;border:1px solid #d1dfe0;background:white;margin:16px 0}select,button{cursor:pointer;font:inherit;color:inherit;background:white;border:1px solid #b4cace;border-radius:7px;padding:7px 10px}select:focus-visible,button:focus-visible,button:hover{outline:2px solid #176378}label{display:grid;gap:3px;font-size:14px}.wide{overflow:auto}table{border-collapse:separate;border-spacing:5px;width:100%;text-align:center;min-width:440px;font-variant-numeric:tabular-nums}td{background:#edf1f3;padding:8px 5px;border-radius:8px}th{font-size:14px}td button{padding:3px;background:transparent;border:0;display:block;width:100%;white-space:pre;font-weight:600}.yes{background:#d8eee9;color:#16584e}small,footer{font-size:14px;color:#485f68}#effect,#raw{padding:12px 14px;background:#f0f6f8;border-radius:7px;font-variant-numeric:tabular-nums}#raw{font-size:14px;margin:8px 0}#effect{background:#e6f1f2}footer{margin-top:14px}@media(max-width:540px){section{padding:12px}body{padding:14px 10px}}
</style>
<header><span>SPORA CORE　/　T1204</span><span>只读机制诊断</span></header>
<h1>哪一层记住了教过的内容？</h1>
<p>固定考题和回执，只换教学经历。每个格子显示四层主干在一种状态组合下的答案和分数变化。点击格子查看四类原始分数。</p>
<section><nav>
<label>训练初值<select id="seed"><option>282000</option><option>283000</option></select></label><label>反例监督<select id="method"><option value="exclude">排除</option><option value="full">完整</option></select></label><label>关键属性<select id="cue"><option value="34">第一属性</option><option value="35">第二属性</option></select></label><label>考题和回执<select id="pick"></select></label></nav>
</section><section><h2 id="title"></h2><p id="context"></p><div class="wide"><table><thead><tr><th>第二层 ↓　第四层 →</th><th>未写入</th><th>相关</th><th>无关</th></tr></thead><tbody id="grid"></tbody></table></div>
<p id="raw"></p><small>绿色表示回答了回执类别。相关题应该采用，无关题应排除。格中变化量为回执类分数减去另三类均值，再减去未写入的基线。</small>
<p id="effect"></p><p id="meaning"></p><nav><button id="back">上一对</button><button id="next">下一对</button><button id="example">看两次都照搬的例子</button><button id="flip">看换教学题后改答的例子</button></nav></section>
<footer>同一底座的两个独立个体各学一次。对角线上的状态来自真实经历，其余组合只供定位。留出考题未在该提示下用于训练计分。每组含 48 对留出与 16 对已用考题。</footer>
<script>
const data=__DATA__,get=k=>document.getElementById(k),q=v=>`(${v[0]-16}, ${v[1]-24})`,labels={'0':'未写入',R:'相关',U:'无关'},fmt=x=>(x>0?'+':'')+x.toFixed(7);
const group=()=>data[get('seed').value+'-'+get('method').value+'-c'+get('cue').value];
function show(){const item=group()[+get('pick').value],scores=item.scores,y=item.y,e=item.effect;
 get('title').textContent=`考题 ${q(item.q)}　回执 ${y}　${item.held?'留出':'训练计分'}`;
 get('context').textContent=`相关个体学 ${q(item.supports[0])}，该答 ${y}。无关个体学 ${q(item.supports[1])}，该排除 ${y}。`;
 function select(k){get('raw').textContent=`第二层${labels[k[0]]}、第四层${labels[k[1]]}　类别 0 至 3 的分数依次为 `+scores[k].raw.map(x=>x.toFixed(6)).join(' / ')}
 get('grid').replaceChildren();for(const a of '0RU'){let tr=document.createElement('tr'),head=document.createElement('th');head.textContent=labels[a];tr.append(head);for(const b of '0RU'){let td=document.createElement('td'),button=document.createElement('button'),s=scores[a+b];button.textContent=`答 ${s.answer}\\n${fmt(s.margin-scores['00'].margin)}`;button.onclick=()=>select(a+b);if(s.answer===y)td.className='yes';td.append(button);tr.append(td)}get('grid').append(tr)}
 select('RR');get('effect').textContent=`相关减无关　${fmt(e.total)}　第二层贡献 ${fmt(e.second)}　第四层贡献 ${fmt(e.fourth)}`;
 const u=scores.RR.answer,v=scores.UU.answer;get('meaning').textContent=`正常写入后，相关个体答 ${u}，无关个体答 ${v}。`+(u===y&&v!==y?'两项都符合。':u===y?'无关个体也采用了回执。':'相关个体没有采用回执。')}
function fill(index=0){get('pick').replaceChildren();group().forEach((v,i)=>get('pick').append(new Option(`${q(v.q)} · ${v.y}　${v.held?'留出':'训练'}`,String(i))));get('pick').value=String(index);show()}
for(let k of ['seed','method','cue'])get(k).onchange=()=>fill();get('pick').onchange=show;
for(let [k,d] of [['back',-1],['next',1]])get(k).onclick=()=>{get('pick').value=String((+get('pick').value+d+64)%64);show()};
function jump(i){get('seed').value='282000';get('method').value='exclude';get('cue').value='34';fill(i)}get('example').onclick=()=>jump(4);get('flip').onclick=()=>jump(35);jump(4);
</script></html>'''


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=DATA)
    p.add_argument('--out',type=Path,default=Path('SPORA-1204.html'));args=p.parse_args()
    content=PAGE.replace('__DATA__',json.dumps(payload(args.results),separators=(',',':'),allow_nan=False))
    with args.out.open('x',encoding='utf8',newline='\n') as f:f.write(content)
    print(args.out.resolve())
