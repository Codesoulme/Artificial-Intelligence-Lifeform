"""Local interactive paired comparison. The saved page makes no network requests."""
import argparse,json
from pathlib import Path
from evaluate import STORE,evaluate

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA · 提示切换</title><style>
*{box-sizing:border-box}body{max-width:1060px;margin:auto;padding:26px 16px 45px;background:#f3f5f5;color:#192d3d;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}h1{font-size:clamp(22px,4vw,32px);margin:10px 0}h2{font-size:19px;margin:0 0 10px}p{margin:6px 0 14px}header,nav,.pair{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{justify-content:space-between;color:#156960;font-weight:bold;font-size:14px}section{margin-top:16px;border:1px solid #d4dfe2;background:#fff;border-radius:14px;padding:18px}label{display:grid;gap:4px;font-size:14px}select,button{font:inherit;padding:7px;border:1px solid #b2c4c9;background:white;border-radius:7px;color:inherit;cursor:pointer}button:hover,:focus-visible{outline:2px solid #116157}nav{align-items:end}small,footer,th{font-size:14px;color:#445e6e}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:9px;border-bottom:1px solid #dce6e7}th:first-child,td:first-child{text-align:left}tbody tr:nth-child(even){background:#f0f7f6}td.pass{color:#146952;font-weight:bold}td.fail{color:#984d29}.pair p{flex:1 1 260px;padding:10px;border-radius:8px;background:#e9f1f8}.pair p+p{background:#f7efdf}#summary{margin-top:14px;padding:10px 12px;border-left:3px solid #26736a;background:#f0f7f6}footer{margin-top:18px}@media(max-width:540px){body{padding:14px 9px}section{padding:10px}th,td{padding:7px}.pair{gap:0}.pair p{margin:5px 0}}
</style>
<header><span>SPORA CORE　/　T1207</span><span>同一坐标 · 切换提示</span></header>
<h1>换了判断依据，答案能跟着变吗？</h1>
<p>每条经历只有一次教学和一条可靠回执。提示 A 表示第一属性决定类别，提示 B 表示第二属性决定类别。每个属性取值对应不同类别。选定一道题，看同一段教学在两种提示下怎样从相关变成无关。</p>
<section><nav><label>训练初值<select id="seed"><option>283000</option><option>282000</option></select></label><label>考题 (A, B) · 回执 · 分组<select id="pick"></select></label><button id="prev">上一对</button><button id="next">下一对</button></nav>
<div class="pair"><p id="r"></p><p id="u"></p></div><div class="scroll"><table><thead><tr><th>训练方法</th><th>提示</th><th>写前回答</th><th>共享 A 后</th><th>共享 B 后</th><th>该用时采用</th><th>无关时排除</th><th>两项通过</th></tr></thead><tbody id="pairs"></tbody></table></div>
<p id="detail"></p><h2>只换回执，排序组会改答吗？</h2>
<div class="scroll"><table><thead><tr><th>提示</th><th>回执</th><th>相关回答</th><th>无关回答</th><th>两项通过</th></tr></thead><tbody id="sweep"></tbody></table></div><small>两种提示都用同一考题、回执和两个教学坐标。表中每次写入都从独立初态开始，仅在离线分析时并列比较。</small></section>
<section><h2>同一训练初值的全部留出题</h2><div class="scroll"><table><thead><tr><th>训练方法</th><th>提示</th><th>相关采用</th><th>无关复述</th><th>通过 /48</th><th>错提示 /48</th><th>错配 /144</th><th>旧题损坏 /1024</th></tr></thead><tbody id="aggregate"></tbody></table></div>
<p id="summary"></p><small>每种提示有 12 个未在该提示下计入训练损失的坐标，各测四种回执。错配组穷举其余三种回执，仍按原回执判定。旧题损坏只计写前正确、写后错误的次数。</small></section>
<section><h2>离线训练期间的旧题成绩</h2><div class="scroll"><table><thead><tr><th>训练方法</th><th>起点 /16</th><th>24 步</th><th>48 步</th><th>72 步</th><th>96 步</th><th>原对后错</th></tr></thead><tbody id="curve"></tbody></table></div><small>三个分支使用相同样本。原序的正反例共享考题和提示，重排后两行的教学与考题坐标都相同、提示相反。排序组在重排基础上额外比较两行的回执类别分数与其他类别的相对差距。</small></section>
<footer>仅限合成四分类。模拟器提供真实回执、提示和题目。四层网络输出类别。每段经历中的个人写入与离线训练的共享参数更新分开记录。重复坐标不能当作独立样本。</footer>
<script>
const data=__DATA__,get=k=>document.getElementById(k),methods=['ordinary','paired','rank'],names=['原序','重排','重排加排序'],xy=q=>`(${q[0]-16}, ${q[1]-24})`;
function row(target,values,pass){let tr=document.createElement('tr');for(const v of values){let d=document.createElement('td');d.textContent=v;tr.append(d)}if(pass!==undefined)tr.lastChild.className=pass?'pass':'fail';get(target).append(tr)}
function group(){return data.results[get('seed').value]}
function show(){const g=group().methods,j=Number(get('pick').value),b=g.ordinary.cues['34'].cases[j];get('pairs').replaceChildren();
 get('r').textContent=`教学 ${xy(b.supports[0])} 共享 A，收到 ${b.receipt}。提示 A 时应答 ${b.receipt}，提示 B 时应排除它。`;
 get('u').textContent=`教学 ${xy(b.supports[1])} 共享 B，收到 ${b.receipt}。提示 B 时应答 ${b.receipt}，提示 A 时应排除它。`;
 let n=0;methods.forEach((k,i)=>{let both=true;for(const c of ['34','35']){const x=g[k].cues[c].cases[j],r=x.related===x.receipt,u=x.other!==x.receipt,ok=r&&u;both=both&&ok;const z=c==='34'?[x.related,x.other]:[x.other,x.related];row('pairs',[names[i],c==='34'?'A':'B',x.frozen,...z,r?'是':'否',u?'是':'否',ok?'是':'否'],ok)}n+=Number(both)});
 get('sweep').replaceChildren();for(const c of ['34','35'])for(const r of g.rank.cues[c].cases.slice(j-j%4,j-j%4+4)){
  const ok=r.related===r.receipt&&r.other!==r.receipt;row('sweep',[c==='34'?'A':'B',r.receipt,r.related,r.other,ok?'是':'否'],ok)}
 get('detail').textContent=`考题 ${xy(b.query)} 在这条回执下，有 ${n}/3 种方法能在两种提示下都通过。`}
function render(){const g=group();for(const id of ['aggregate','curve'])get(id).replaceChildren();
 methods.forEach((k,i)=>{const t=g.training[k];row('curve',[names[i],t.before,...t.curve.map(v=>v.old),t.offlineDamage]);for(const c of ['34','35']){let a=g.methods[k].cues[c],m=a.held;row('aggregate',[names[i],c==='34'?'A':'B',m.related,m.repeat,m.joint,m.wrong,m.mismatch,a.damage])}});
 get('summary').textContent='两种提示下都通过的留出题为'+methods.map((k,i)=>`${names[i]} ${g.methods[k].both}/48`).join('，')+'。';
 const pick=get('pick'),items=g.methods.ordinary.cues['34'].cases,prev=pick.value;pick.replaceChildren();items.forEach((x,i)=>pick.append(new Option(`${xy(x.query)} · ${x.receipt} · ${x.held?'留出':'训练'}`,String(i))));pick.value=prev||'19';show()}
get('seed').onchange=render;get('pick').onchange=show;
for(const [k,d] of [['next',1],['prev',-1]])get(k).onclick=()=>{get('pick').value=String((Number(get('pick').value)+d+64)%64);show()};render();
</script></html>'''


def render(score):return PAGE.replace('__DATA__',json.dumps(score,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--results',type=Path,default=STORE)
    cli.add_argument('--out',type=Path,default=Path('SPORA-1207.html'));args=cli.parse_args()
    body=render(evaluate(args.results))
    with args.out.open('x',encoding='utf8',newline='\n') as f:f.write(body)
    print(args.out.resolve())
