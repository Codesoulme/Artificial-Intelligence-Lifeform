"""Generate an offline, read-only comparison of the archived T1201 probe contrasts."""
import argparse
from pathlib import Path
import gzip
import json


def page(path):
    reports=json.loads(gzip.decompress(path.read_bytes()))
    selected={k:dict(pairs=r['pairs'],matrix=r['matrix']) for k,r in reports.items()}
    return HTML.replace('__DATA__',json.dumps(selected,allow_nan=False,separators=(',',':')))


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA T1201 · 哪个属性影响反馈</title>
<style>
*{box-sizing:border-box}body{max-width:950px;margin:auto;background:#f5f6f3;color:#183a36;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif;padding:28px 20px 64px}h1{font-size:clamp(24px,4vw,36px);margin:14px 0 4px}h2{font-size:18px;margin:0 0 8px}header,.line,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between;font-weight:bold;color:#186358}p{margin:6px 0 14px}small,footer,header{font-size:14px}button,select{font:inherit;cursor:pointer;color:inherit;border:1px solid #bfcfc8;border-radius:8px;background:white;padding:7px 10px}button:hover,button:focus-visible,button[aria-pressed=true]{outline:2px solid #163e36;outline-offset:1px}section{background:white;border:1px solid #d7e2dd;border-radius:14px;padding:18px;margin:16px 0}.scroll{overflow-x:auto;padding:5px}#grid{display:grid;grid-template-columns:auto repeat(4,1fr);min-width:440px;gap:7px;text-align:center;align-items:center}#grid button{font-variant-numeric:tabular-nums;font-size:15px;padding:7px 1px}#grid small{display:block;color:#50635f}.plus{background:#dcf1e7}.minus{background:#fbe5d8}.note{padding:12px 15px;background:#edf5f0;border-radius:8px}#detail{font-variant-numeric:tabular-nums}footer{color:#52655f}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}td,th{padding:6px 10px;border-bottom:1px solid #e0e8e4}th:first-child,td:first-child{text-align:left}th{font-size:14px}@media(max-width:560px){body{padding:16px 10px}section{padding:12px}button,select{font-size:14px}}
</style><header><span>SPORA CORE　/　T1201</span><span>原始档案 · 离线诊断</span></header>
<h1>模型更看重哪个属性？</h1><p>固定考题和一条回执，只换教学题。两组教学题都和考题共享一个属性。看哪一组让回执类别的相对分数上升更多。</p>
<nav><button id="positive">看首批第一属性</button><button id="negative">看复验第二属性</button></nav>
<section><div class="line"><select id="model" aria-label="底座"></select><select id="cue" aria-label="提示"></select><select id="y" aria-label="回执"></select></div>
<p id="summary" class="note"></p><div class="scroll"><div id="grid"></div></div>
<small>每格对应一道考题，行、列分别是第一和第二属性。数字为两组的平均分数差，单位为原始分数的百万分之一。正数偏向指定属性，负数偏向另一属性。无提示时固定比较第一属性减第二属性。点选格子可查六道教学题。</small></section>
<section><h2 id="focus"></h2><p id="detail"></p><div class="scroll"><table><thead><tr><th>仅共享的属性</th><th>三道教学题</th><th>处理后的平均分</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<footer>这里对四个回执世界和 16 道教学题做了离线比较，并扣除教学题、考题各自的平均影响。表中数值不能当作单个个体的实时得分或准确率。</footer>
<script>
const data=__DATA__, e=k=>document.getElementById(k), make=(t,s)=>{let n=document.createElement(t);n.textContent=s;return n};
const val=x=>(x>0?'+':'')+(x*1e6).toFixed(3), q=i=>`(${Math.floor(i/4)},${i%4})`;
let j=0;
function fill(k,items){for(const [v,t] of items){const o=make('option',t);o.value=String(v);e(k).append(o)}e(k).onchange=render}
fill('model',[['b0-multi','首批 · 多任务'],['b1-multi','复验 · 多任务'],['b0-single','首批 · 单任务'],['b1-single','复验 · 单任务']]);fill('cue',[[34,'提示第一属性'],[35,'提示第二属性'],[33,'无提示']]);fill('y',[0,1,2,3].map(v=>[v,'回执 '+v]));
function render(){let c=+e('cue').value,y=+e('y').value,r=data[e('model').value+'-'+c],p=r.pairs;
e('summary').textContent=`全部四种回执合计，64 项中 ${p.positive} 项为正。均差 ${val(p.mean)}，配对胜率 ${(100*p.rate).toFixed(2)}%。预设均差门槛为 +100，胜率门槛为 60%。`;
let g=e('grid');g.replaceChildren();for(const t of ['行 / 列',0,1,2,3])g.append(make('span',t));
for(let i=0;i<16;i++){if(i%4===0)g.append(make('span',Math.floor(i/4)));let x=p.gaps[y][i],b=make('button',val(x));b.className=x>1e-12?'plus':x< -1e-12?'minus':'';b.setAttribute('aria-pressed',i===j);b.append(make('small',q(i)));b.onclick=()=>{j=i;render()};g.append(b)}
e('focus').textContent=`考题 ${q(j)}　回执 ${y}`;let w=p.perProbeWins[y][j],t=p.perProbeTies[y][j];e('detail').textContent=`九次两两比较中，前一组 ${w} 胜、${t} 平、${9-w-t} 负。均差 ${val(p.gaps[y][j])}。`;
e('rows').replaceChildren();for(const a of (c===35?[1,0]:[0,1])){let ids=Array.from({length:16},(_,i)=>i).filter(i=>i!==j&&(a?i%4===j%4:Math.floor(i/4)===Math.floor(j/4)));let m=ids.reduce((s,i)=>s+r.matrix[i][y][j],0)/3;const row=make('tr','');for(const t of [a?'第二属性':'第一属性',ids.map(q).join('　'),val(m)])row.append(make('td',t));e('rows').append(row)}}
function jump(m,c,y){e('model').value=m;e('cue').value=String(c);e('y').value=String(y);j=0;render()}
e('positive').onclick=()=>jump('b0-multi',34,1);e('negative').onclick=()=>jump('b1-multi',35,0);e('positive').onclick();
</script></html>'''


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('SPORA-1201.html'))
    args=cli.parse_args()
    content=page(Path(__file__).resolve().parent/'results/cases.json.gz')
    with args.out.open('x',encoding='utf8',newline='\n') as handle:handle.write(content)
    print(args.out.resolve())
