"""Local interactive paired comparison. The saved page makes no network requests."""
import argparse,json
from pathlib import Path
from analyze import STORE,analyze

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA · 读写对齐</title><style>
*{box-sizing:border-box}body{max-width:1060px;margin:auto;padding:26px 16px 45px;background:#f3f5f5;color:#192d3d;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}h1{font-size:clamp(22px,4vw,32px);margin:10px 0}h2{font-size:19px;margin:0 0 10px}p{margin:6px 0 14px}header,nav,.pair{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{justify-content:space-between;color:#156960;font-weight:bold;font-size:14px}section{margin-top:16px;border:1px solid #d4dfe2;background:#fff;border-radius:14px;padding:18px}label{display:grid;gap:4px;font-size:14px}select,button{font:inherit;padding:7px;border:1px solid #b2c4c9;background:white;border-radius:7px;color:inherit;cursor:pointer}button:hover,:focus-visible{outline:2px solid #116157}nav{align-items:end}small,footer,th{font-size:14px;color:#445e6e}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:9px;border-bottom:1px solid #dce6e7}th:first-child,td:first-child{text-align:left}tbody tr:nth-child(2){background:#e5f4f1}td.pass{color:#146952;font-weight:bold}td.fail{color:#984d29}.pair p{flex:1 1 260px;padding:10px;border-radius:8px;background:#e9f1f8}.pair p+p{background:#f7efdf}#summary{margin-top:14px;padding:10px 12px;border-left:3px solid #26736a;background:#f0f7f6}footer{margin-top:18px}@media(max-width:540px){body{padding:14px 9px}section{padding:10px}th,td{padding:7px}.pair{gap:0}.pair p{margin:5px 0}}
</style>
<header><span>SPORA CORE　/　T1206</span><span>同一考题 · 两段经历</span></header>
<h1>读写更接近，能分清哪条经历有用吗？</h1>
<p>环境指明 A 或 B 决定类别，每个取值对应不同类别。三种写法都由同一套四层网络作答。只改写入键的投影，读出保持不变。</p>
<section><nav><label>训练初值<select id="seed"><option>282000</option><option>283000</option></select></label><label>监督方式<select id="method"><option value="full">完整</option><option value="exclude">排除</option></select></label><label>关键属性<select id="cue"><option value="34">A</option><option value="35">B</option></select></label><label>观察层<select id="layer"><option>2</option><option>4</option></select></label></nav>
<p id="summary"></p><div class="scroll"><table><thead><tr><th>写入方式</th><th>相关相似度</th><th>无关相似度</th><th>配对差</th><th>排序过线 /12</th><th>边际差</th><th>通过 /48</th><th>旧题损坏 /1024</th></tr></thead><tbody id="aggregate"></tbody></table></div><small>显示留出题的中位数。配对差先逐题相减再取中位数。排序过线要求相似度差大于 0.0001，按考题去重。边际是回执类别分数减其余最高分，边际差比较两段经历带来的增量。</small></section>
<section><h2>逐题看两次回答</h2><nav><label>考题 (A, B) · 回执 · 分组<select id="pick"></select></label><button id="prev">上一对</button><button id="next">下一对</button></nav>
<div class="pair"><p id="r"></p><p id="u"></p></div>
<div class="scroll"><table><thead><tr><th>写入方式</th><th>写前相似度差</th><th>写后相似度差</th><th>边际差</th><th>未写入</th><th>相关回答</th><th>无关回答</th><th>两边通过</th></tr></thead><tbody id="pairs"></tbody></table></div>
<p id="detail"></p><small>写前与写后比较同一教学键和各自的末位查询。第四层查询会受第二层写入影响。每段经历只收到一条回执，所有考题只读。</small></section>
<footer>两种监督各使用两个训练初值。提示与题型由模拟器提供。训练组指考题曾在该提示下用于离线计算损失。每个考题按四种回执重复，计数不能视为独立样本数。</footer>
<script>
const data=__DATA__,get=k=>document.getElementById(k),arms=['native','tied','shuffle'],names=['原生','共用','打乱'],num=x=>x.toFixed(6),xy=q=>`(${q[0]-16}, ${q[1]-24})`;
function row(target,values,pass){let tr=document.createElement('tr');for(const v of values){let d=document.createElement('td');d.textContent=v;tr.append(d)}if(pass!==undefined)tr.lastChild.className=pass?'pass':'fail';get(target).append(tr)}
function group(){return data.conditions[`${get('seed').value}-${get('method').value}-c${get('cue').value}`]}
function show(){let g=group().arms,j=Number(get('pick').value),l=get('layer').value,b=g.tied.cases[j];get('pairs').replaceChildren();
 get('r').textContent=`相关教学 ${xy(b.supports[0])} 收到 ${b.receipt}，考题应答 ${b.receipt}。`;
 get('u').textContent=`无关教学 ${xy(b.supports[1])} 收到 ${b.receipt}，考题应排除 ${b.receipt}。`;
 arms.forEach((k,i)=>{let a=g[k].cases[j],v=a.angles[l],ok=a.answers[0]===a.receipt&&a.answers[1]!==a.receipt;row('pairs',[names[i],num(v.pre[0]-v.pre[1]),num(v.post[0]-v.post[1]),num(a.delta),a.frozen,...a.answers,ok?'是':'否'],ok)});
 get('detail').textContent=`共用投影时，相关经历让回执边际改变 ${num(b.changes[0])}，无关经历使它改变 ${num(b.changes[1])}。把提示换错后，两边分别答 ${b.wrong.join(' 和 ')}。`}
function render(){let g=group(),l=get('layer').value;get('aggregate').replaceChildren();
 arms.forEach((k,i)=>{let a=g.arms[k],v=a.held,m=v[l];row('aggregate',[names[i],num(m.r),num(m.u),num(m.gap),m.positive,num(v.delta),v.joint,a.old.lost])});
 get('summary').textContent=`共用投影在本条件下，所选层的对齐检验${g.gates[l]?'通过':'未过'}，边际检验${g.gates.margin?'通过':'未过'}，迁移检验${g.gates.answers?'通过':'未过'}。`;
 const pick=get('pick'),items=g.arms.tied.cases,prev=pick.value;pick.replaceChildren();items.forEach((x,i)=>pick.append(new Option(`${xy(x.query)} · ${x.receipt} · ${x.held?'留出':'训练'}`,String(i))));pick.value=prev||String(items.findIndex(x=>x.held));show()}
for(const k of ['seed','method','cue','layer'])get(k).onchange=render;get('pick').onchange=show;
for(const [k,d] of [['next',1],['prev',-1]])get(k).onclick=()=>{get('pick').value=String((Number(get('pick').value)+d+64)%64);show()};render();
</script></html>'''


def render(score):return PAGE.replace('__DATA__',json.dumps(score,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--results',type=Path,default=STORE)
    cli.add_argument('--out',type=Path,default=Path('SPORA-1206.html'));args=cli.parse_args()
    body=render(analyze(args.results))
    with args.out.open('x',encoding='utf8',newline='\n') as f:f.write(body)
    print(args.out.resolve())
