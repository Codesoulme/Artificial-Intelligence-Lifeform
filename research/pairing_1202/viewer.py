"""Offline paired replay. Rebuild the displayed examples from the raw test archives."""
import argparse
from pathlib import Path
import json
from score import score, read


def payload(root):
    data=score(root)
    choices={}
    for r in data:
        seen=set()
        for n in (24,48,72,96):
            block=read(root/f"{r['seed']}-paired-s{n}/train.json")
            for step in block['records']:
                for _,q,y,_ in step['rows'][:2]:seen.add((tuple(q),y))
        for cue,pair in r['results'].items():
            a,b=(pair[k]['cases'] for k in ('paired','mixed'))
            assert len(a)==len(b)==64
            for i,(x,y) in enumerate(zip(a,b,strict=True)):
                assert all(x[k]==y[k] for k in ('query','receipt','supports'))
                assert x['receipt']==i%4
                assert x['query']==(16+i//16,24+(i//4)%4,int(cue))
                for case in (x,y):case['seen']=(case['query'],case['receipt']) in seen
            assert sum(c['seen'] for c in a)==48
            choices[f"{r['seed']}-{cue}"]=dict(paired=a,mixed=b)
    return choices


PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA T1202 · 同样的回执，两种经历</title>
<style>
*{box-sizing:border-box}body{max-width:960px;margin:auto;padding:26px 22px 58px;color:#183833;background:#f6f6f2;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}h1{font-size:clamp(24px,4vw,34px);margin:15px 0 5px}header,.line,nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;font-weight:600;color:#195f52}p{margin:5px 0 15px}small,footer,header{font-size:14px}button,select{font:inherit;cursor:pointer;color:inherit;border:1px solid #bdcec5;border-radius:8px;background:white;padding:7px 11px}button:hover,button:focus-visible,button[aria-pressed=true]{outline:2px solid #163e36;outline-offset:1px}section{background:white;border:1px solid #d6e1dc;border-radius:13px;padding:18px;margin:15px 0}h2{font-size:18px;margin:0 0 8px}#grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;padding:4px}#grid button{padding:7px 2px}#grid small{display:block;font-size:13px}.note{padding:12px 14px;background:#edf4f0;border-radius:8px}.wide{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:center;font-variant-numeric:tabular-nums}td,th{padding:8px 10px;border-bottom:1px solid #e0e8e4}td:first-child,th:first-child{text-align:left}th{font-size:14px}.yes{background:#dff1e9;color:#155340}.no{background:#fff0e4;color:#843c13}footer{color:#506763}label{display:grid;gap:3px;font-size:14px}select{font-size:16px}@media(max-width:540px){body{padding:16px 10px}section{padding:12px}button{font-size:14px}#grid{gap:6px}}
</style>
<header><span>SPORA CORE　/　T1202</span><span>单次写入 · 离线回放</span></header>
<h1>同样的回执，两种经历</h1>
<p>两个个体从相同权重开始，分别学一道题，收到同一类别的回执，再回答同一道新题。一个应该采用这个类别，另一个应该排除它。选一格查看两种训练方式的实际回答。</p>
<section><div class="line"><label>训练初值<select id="seed"></select></label><label>哪个属性决定类别<select id="cue"></select></label><label>收到的回执<select id="y"></select></label></div>
<p class="note" id="summary"></p><div id="grid"></div><small>每格上方是考题的两个属性，下方是成对组和打散组的判断。✓ 表示两个个体都做对了采用或排除的决定。</small></section>
<section><h2 id="focus"></h2><p id="relation"></p><p class="note" id="exposure"></p><div class="wide"><table><thead><tr><th>训练方式</th><th>不写入</th><th>相关时的回答</th><th>无关时的回答</th><th>两边都满足</th></tr></thead><tbody id="rows"></tbody></table></div><p id="interpret"></p><nav><button id="failure">看一组失败</button><button id="different">看两种训练的分歧</button><button id="success">看打散组成功例</button><button id="novel">看未见搭配</button></nav></section>
<footer>属性按 0 至 3 显示。已知任务是一一映射，教师明确指出关键属性。无关项只能排除一种类别，其余三种仍无法区分。不同回执来自独立分支，单个个体只看到一条反馈。</footer>
<script>
const data=__DATA__,e=k=>document.getElementById(k),node=(t,s)=>{const a=document.createElement(t);a.textContent=s;return a};
const q=a=>`(${a[0]-16}, ${a[1]-24})`,yes=r=>r.related===r.receipt&&r.other!==r.receipt,mark=v=>v?'✓':'×';let j=0;
function fill(k,options){for(const [v,t] of options){let a=node('option',t);a.value=String(v);e(k).append(a)}e(k).onchange=render}
fill('seed',[[280000,'首批 · 280000'],[281000,'复验 · 281000']]);fill('cue',[[34,'第一属性'],[35,'第二属性']]);fill('y',[0,1,2,3].map(i=>[i,'类别 '+i]));
function render(){const p=data[e('seed').value+'-'+e('cue').value],y=+e('y').value,a=p.paired[j*4+y],b=p.mixed[j*4+y];
 e('summary').textContent=`四种回执合计 64 对，成对训练满足 ${p.paired.filter(yes).length} 对，打散训练满足 ${p.mixed.filter(yes).length} 对。`;
 e('grid').replaceChildren();for(let i=0;i<16;i++){let v=p.paired[4*i+y],w=p.mixed[4*i+y],button=node('button',q(v.query));button.append(node('small',`成${mark(yes(v))} 散${mark(yes(w))}`));button.setAttribute('aria-pressed',j===i);button.onclick=()=>{j=i;render()};e('grid').append(button)}
 e('focus').textContent=`考题 ${q(a.query)}　回执 ${y}`;e('relation').textContent=`教 ${q(a.supports[0])} 时应回答 ${y}。教 ${q(a.supports[1])} 时应排除 ${y}。`;
 e('exposure').textContent=`训练中${a.seen?'见过':'没见过'}这道考题与回执的搭配。两种教学题与该考题的配对都未教过。`;
 e('rows').replaceChildren();for(const [title,r] of [['成对',a],['打散',b]]){let tr=node('tr','');tr.append(node('td',title),node('td',String(r.frozen)));for(const [v,ok] of [[r.related,r.related===y],[r.other,r.other!==y],['',yes(r)]]){let cell=node('td',`${v} ${mark(ok)}`);cell.className=ok?'yes':'no';tr.append(cell)}e('rows').append(tr)}
 e('interpret').textContent=a.related===a.other?'成对组在两种经历下给出同一个答案，因此至少有一边不满足条件。':yes(a)?'成对组在这一对经历中满足了两个条件。':'成对组给出了不同答案，但仍有条件未满足。';
}
function jump(key,i){const [seed,cue]=key.split('-');e('seed').value=seed;e('cue').value=cue;e('y').value=String(i%4);j=Math.floor(i/4);render()}
for(const [name,filter] of [['success',(a,b)=>yes(b)],['novel',(a,b)=>!a.seen],['failure',(a,b)=>!yes(a)],['different',(a,b)=>a.related!==b.related||a.other!==b.other]]){let found=false;for(const [k,p] of Object.entries(data)){const i=p.paired.findIndex((a,j)=>filter(a,p.mixed[j]));if(i>=0){found=true;e(name).onclick=()=>jump(k,i);break}}e(name).hidden=!found}
jump('280000-34',0);
</script></html>'''


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('SPORA-1202.html'))
    cli.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    args=cli.parse_args()
    data=json.dumps(payload(args.results),allow_nan=False,separators=(',',':'))
    with args.out.open('x',encoding='utf8',newline='\n') as f:f.write(PAGE.replace('__DATA__',data))
    print(args.out.resolve())
