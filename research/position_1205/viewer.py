"""Offline view of input ordering, native write distances and actual paired answers."""
import argparse,json
from pathlib import Path
from analyze import STORE,analyze

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA · 教学顺序</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:28px 16px 60px;max-width:1000px;background:#f4f6f6;color:#172f39;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}header,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;color:#1a6461;font-weight:700;font-size:14px}h1{font-size:clamp(24px,4vw,34px);margin:13px 0 6px}h2{font-size:19px;margin:0 0 9px}p{margin:5px 0 12px}section{padding:18px;border:1px solid #d2dfdf;border-radius:14px;background:white;margin:15px 0}label{display:grid;font-size:14px;gap:3px}button,select{font:inherit;color:inherit;background:white;border:1px solid #aec3ca;border-radius:7px;padding:6px 9px;cursor:pointer}select:focus-visible,button:focus-visible,button:hover{outline:2px solid #1b746a}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums;text-align:center}th,td{padding:7px 9px;border-bottom:1px solid #e0e6e5}th,footer,small{font-size:14px;color:#3a565f}th:first-child,td:first-child{text-align:left}tr.selected{background:#e4f3ef}td.numeric{background:linear-gradient(90deg,#c3e6df var(--width),transparent var(--width))}#focus,#result{background:#edf5f4;border-radius:9px;padding:10px 14px;margin:12px 0}#result{background:#f8f3e7}button[aria-pressed=true]{color:white;background:#145950}footer{margin:14px 0}#buttons{margin-top:12px}@media(max-width:560px){section{padding:10px}body{padding:16px 10px}th,td{padding:7px}}
</style>
<header><span>SPORA CORE　/　T1205</span><span>冻结权重 · 六种排列</span></header>
<h1>把属性放到最后，模型能用好它吗？</h1>
<p>A、B 是两个属性，C 指明哪一个决定类别。训练顺序为 ABC。选择一个属性，观察只改它时，写入前的投影与写入后的矩阵各变了多少。</p>
<section><nav><label>初值<select id="seed"><option>282000</option><option>283000</option></select></label><label>监督<select id="method"><option value="full">完整</option><option value="exclude">排除</option></select></label><label>关键属性<select id="cue"><option value="34">A</option><option value="35">B</option></select></label><label>观察层<select id="layer"><option>2</option><option>4</option></select></label><label>改动属性<select id="attr"><option>A</option><option>B</option></select></label></nav>
<p id="focus"></p><div class="scroll"><table><thead><tr><th>教学顺序</th><th>位置 1</th><th>位置 2</th><th>位置 3</th><th>写后距离</th><th>首答改变 /64</th><th>原序问 /48</th><th>同序问 /48</th></tr></thead><tbody id="matrix"></tbody></table></div>
<small>各列数值是距离中位数。前三列共用色条尺度，只有第三位置实际写入。写后距离单独缩放。首答改变相对 ABC 计算。最后两列仅统计留出题的两边同时满足次数。</small></section>
<section><h2>逐对核对作答</h2><nav><label>考题和回执<select id="pick"></select></label><button id="prev">上一对</button><button id="next">下一对</button></nav>
<p id="case"></p><div class="scroll"><table><thead><tr><th>考题顺序</th><th>写入前</th><th>相关时答</th><th>无关时答</th><th>两项满足</th><th>错误提示两答</th></tr></thead><tbody id="answers"></tbody></table></div>
<p id="result"></p><small>错误提示同时改变教学题和考题中的 C，坐标与回执不变，仍按原规则评分。未写入时两个个体对同一道题答得一样。</small></section>
<footer>网络只收到当前输入和反馈。相关与无关由离线程序配对。换序改变了训练时的输入分布，不能单独证明位置是原因。</footer>
<script>
const all=__DATA__,get=k=>document.getElementById(k),el=(t,s)=>{const a=document.createElement(t);a.textContent=s;return a},ord=['ABC','BAC','ACB','CAB','BCA','CBA'];let chosen='ABC';
const current=()=>all[get('seed').value+'-'+get('method').value+'-c'+get('cue').value],q=a=>`(${a[0]-16}, ${a[1]-24})`;
function display(){const r=current().orders[chosen].cases[+get('pick').value],y=r.receipt;get('case').textContent=`教 ${q(r.supports[0])} 应答 ${y}，教 ${q(r.supports[1])} 应排除 ${y}。两边都问 ${q(r.query)}。`;
 get('answers').replaceChildren();for(const k of ['Canonical','Matched']){let tr=document.createElement('tr'),[u,v]=r[k.toLowerCase()];for(const x of [k==='Canonical'?'原序 ABC':'同序 '+chosen,r['off'+k][0],u,v,u===y&&v!==y?'是':'否',r['wrong'+k].join(' / ')])tr.append(el('td',String(x)));get('answers').append(tr)}
 const [a,b]=r.canonical;get('result').textContent=`在 ${chosen} 教学、ABC 提问时，`+(a===y?(b===y?'无关个体也照搬了回执。':'相关个体采用回执，无关个体排除了它。'):'相关个体未采用回执。')}
function render(){const g=current(),a=get('attr').value,l=get('layer').value;const d=g.criteria[l+a],v=d[a],c=d.C;
 get('focus').textContent=`把 ${a} 放末位与把 C 放末位相比，两种排列合并的键距离从 ${c.key.toFixed(5)} 变为 ${v.key.toFixed(5)}，矩阵距离从 ${c.written.toFixed(5)} 变为 ${v.written.toFixed(5)}。`+(d.keyPass&&d.writtenPass?'两项均达到增强门槛。':'未同时达到两项门槛。');
 const data=ord.map(k=>g.orders[k].layers[l][a]),mx=Math.max(...data.flatMap(x=>x.positions)),mv=Math.max(...data.map(x=>x.written));get('matrix').replaceChildren();
 ord.forEach((k,i)=>{const m=g.orders[k],tr=document.createElement('tr'),cell=el('td',''),btn=el('button',k);btn.onclick=()=>{chosen=k;render()};btn.setAttribute('aria-pressed',String(k===chosen));if(k===chosen)tr.className='selected';cell.append(btn);tr.append(cell);[...data[i].positions,data[i].written].forEach((x,j)=>{let td=el('td',x.toFixed(5));td.className='numeric';td.style.setProperty('--width',(100*x/((j<3?mx:mv)||1))+'%');tr.append(td)});for(const x of [m.firstChanged,m.held.canonical.joint,m.held.matched.joint])tr.append(el('td',String(x)));get('matrix').append(tr)});
 const prev=get('pick').value||'4';get('pick').replaceChildren();g.orders[chosen].cases.forEach((r,i)=>get('pick').append(new Option(`${q(r.query)} · ${r.receipt}　${r.held?'留出':'训练'}`,String(i))));get('pick').value=prev;display()}
for(const key of ['seed','method','cue','layer','attr'])get(key).onchange=render;get('pick').onchange=display;
for(const [k,d] of [['prev',-1],['next',1]])get(k).onclick=()=>{get('pick').value=String((+get('pick').value+d+64)%64);display()};render();
</script></html>'''


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--results',type=Path,default=STORE)
    cli.add_argument('--out',type=Path,default=Path('SPORA-1205.html'));args=cli.parse_args()
    body=PAGE.replace('__DATA__',json.dumps(analyze(args.results),allow_nan=False,separators=(',',':')))
    with args.out.open('x',encoding='utf8',newline='\n') as f:f.write(body)
    print(args.out.resolve())
