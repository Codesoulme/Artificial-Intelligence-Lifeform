"""Build a local, read-only replay of all 32 worlds from the published evidence."""
import argparse
import gzip
import json
from pathlib import Path

STEPS=[0,1,2,4,5,8]
METHODS=['frozen','fast','shift','joint','off','inplace','sgd','hint','swap','oneFast','table']


def payload(root):
    cases=[]
    for batch in (0,1):
        for layout in range(8):
            path=root/f'b{batch}-world-{layout}/trace.json.gz'
            group=json.loads(gzip.decompress(path.read_bytes()))
            for axis,c in enumerate(group['cases']):
                w=c['world']
                assert w['axis']==axis and w['seed']==278100+1000*batch+layout
                scores={}
                for k in METHODS:
                    snapshots=c['results'][k]['snapshots']
                    assert [f['n'] for f in snapshots]==STEPS
                    scores[k]=[f['new'] for f in snapshots]
                    assert all(len(arr)==8 for arr in scores[k])
                    assert [r['receipt'] for r in c['results'][k]['stream']]==[(v+int(k=='shift'))%4 for v in w['feedback']]
                assert scores['fast']==scores['off']
                cases.append(dict(w=w,s=scores))
    assert len(cases)==32
    return dict(cases=cases,steps=STEPS,methods=METHODS)


PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA T1199 · 反馈改变了什么</title>
<style>
*{box-sizing:border-box}body{max-width:1100px;margin:0 auto;padding:32px 22px 64px;background:#f6f6f1;color:#183531;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}header,nav,.flex{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}header{font-size:14px;font-weight:650;color:#186356}h1{font-size:clamp(24px,4vw,36px);margin:20px 0 4px}h2{font-size:18px;margin:2px 0 8px}p{margin:7px 0 14px}small,footer,.sub{color:#4d6862;font-size:14px}section{background:#fff;border:1px solid #d5dfd7;border-radius:13px;padding:18px;margin:16px 0}button,select{cursor:pointer;background:white;color:#174f44;border:1px solid #c4d0c9;border-radius:7px;font:inherit;padding:7px 11px}button[aria-pressed=true],button:hover{color:white;background:#17594d}nav{justify-content:flex-start}#stage{display:flex;flex-wrap:wrap;gap:6px;margin-top:16px}#stage button{flex:1;white-space:nowrap}.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;text-align:center;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:7px 10px;border-bottom:1px solid #e8ece9}th{text-align:left;font-size:14px;font-weight:550}thead th{text-align:center;color:#59716b}td.yes{background:#e2f2eb;color:#0c5848}td.no{color:#904029}td.pick{box-shadow:inset 2px 0 #257763,inset -2px 0 #257763}td.total{font-weight:bold}#receipts{display:flex;flex-wrap:wrap;gap:8px}#receipts span{padding:6px 12px;border-radius:6px;background:#f0f3ef;font-size:14px}#receipts .last{background:#dff1e8}.detail{font-family:Consolas,monospace;font-size:14px;overflow-wrap:anywhere}.callout{padding:13px 16px;background:#eff5f1;border-radius:9px;margin-top:16px}footer{padding-top:12px;border-top:1px solid #b6cbc3}@media(max-width:640px){body{padding:14px 10px}section{padding:12px}button,select{font-size:14px}th,td{padding:6px}#stage button{padding:6px}}
</style><header><span>SPORA CORE　/　T1199</span><span>32 个世界 · 离线档案</span></header>
<h1>改了答案，就代表学会了吗？</h1>
<p class="sub">比较同一组题目在不同反馈下的四层输出。每个世界有八次教学、八道留出题。类别从 0 开始，轴从 1 开始。</p>
<nav><button id="fix">看一次改对</button><button id="break">看一次改错</button><button id="wrong">看一次错转另一错</button></nav>
<section><div class="flex"><h2>选择经历</h2><select id="who" aria-label="世界与属性轴"></select></div>
<div id="stage"></div><p class="sub">下方依次是已见属性对和可靠回执。括号内为回执干预组所见的类别。</p><div id="receipts"></div></section>
<section><h2>八道新题的回答</h2><p class="sub">点击题号查看四类分数。✓ 表示答对，× 表示答错，— 表示弃答。回执加一组按对应的新真值评分。</p>
<div class="wide"><table><thead id="head"></thead><tbody id="body"></tbody></table></div>
<div class="callout" aria-live="polite"><b id="focus"></b><div id="explain"></div><div id="values" class="detail"></div></div></section>
<section><h2>两批实验合计</h2><p id="conclusion"></p><small>每种方案始终使用自己的完整经历。正确提示和互换提示改变输入的末尾符号。门表预先知道只有两条属性轴可选。真值和轴号仅供复核，隐藏提示的模型看不到这些信息。</small></section>
<footer>本页从压缩轨迹生成，仅复看存档。分数为四层输出的原始值，显示时保留六位小数。是否正确按原始精度判定。只展示部分对照，完整 14 组和旧题损伤见研究报告。</footer>
<script>
const data=__JSON__,el=id=>document.getElementById(id),items=data.cases,methods=data.methods;
const title=['冻结','快写','快写 · 回执加一','联合','联合 · 关第三层','仅第三层','普通训练','正确提示','互换提示','单任务快写','门表'];
const top=z=>Array.isArray(z)?z.indexOf(Math.max(...z)):z;
let index=0,step=5,pick=0;
function node(tag,text){const n=document.createElement(tag);n.textContent=text;return n}
function jump(i,j){index=i;pick=j;step=5;draw()}
function draw(){const {w,s}=items[index],n=data.steps[step];el('who').value=String(index);el('stage').replaceChildren();
 data.steps.forEach((v,i)=>{const b=node('button',v+' 例');b.setAttribute('aria-pressed',i===step);b.onclick=()=>{step=i;draw()};el('stage').append(b)});
 el('receipts').replaceChildren();if(!n)el('receipts').append(node('span','尚无回执'));
 for(let j=0;j<n;j++){const y=w.feedback[j];let chip=node('span',`[${w.teach[j].slice(0,2)}] → ${y}（${(y+1)%4}）`);if(j===n-1)chip.className='last';el('receipts').append(chip)}
 const tr=document.createElement('tr');tr.append(node('th','方法'));w.test.forEach((q,j)=>{let cell=node('th',''),b=node('button','题 '+(j+1));b.setAttribute('aria-pressed',j===pick);b.onclick=()=>{pick=j;draw()};cell.append(b);tr.append(cell)});tr.append(node('th','答对'));el('head').replaceChildren(tr);el('body').replaceChildren();
 function row(name,answers,delta=0,truth=false){const r=document.createElement('tr');r.append(node('th',name));let count=0;
 answers.forEach((a,j)=>{let v=top(a),ok=v===(w.labels[j]+delta)%4;count+=ok;const c=node('td',truth?String(v):v===-1?'—':v+(ok?' ✓':' ×'));c.className=(truth?'':ok?'yes':'no')+(j===pick?' pick':'');r.append(c)});let t=node('td',truth?'':`${count}/8`);t.className='total';r.append(t);el('body').append(r)}
 row('原真值',w.labels,0,true);row('加一真值',w.labels.map(v=>(v+1)%4),1,true);methods.forEach((m,i)=>row(title[i],s[m][step],Number(m==='shift')));
 const y=w.labels[pick],pred=m=>top(s[m][step][pick]);el('focus').textContent=`题 ${pick+1}　属性 [${w.test[pick].slice(0,2)}]　正确类别 ${y}`;
 el('explain').textContent=`冻结答 ${pred('frozen')}，快写答 ${pred('fast')}。回执加一后应答 ${(y+1)%4}，实际答 ${pred('shift')}。`;
 el('values').replaceChildren();for(const m of ['frozen','fast','shift','joint'])el('values').append(node('div',title[methods.indexOf(m)]+'　'+s[m][step][pick].map(x=>x.toFixed(6)).join('　')));
}
let fixes=0,breaks=0,wrong=0,changed=0,same=0;const examples={};
items.forEach(({w,s},i)=>{let option=node('option',`${w.seed} · 轴 ${w.axis+1}`);option.value=String(i);el('who').append(option);
 w.labels.forEach((y,j)=>{let a=top(s.frozen[5][j]),b=top(s.fast[5][j]);same+=b===top(s.shift[5][j]);if(a===b)return;changed++;let k=b===y?'fix':a===y?'break':'wrong';if(k==='fix')fixes++;else if(k==='break')breaks++;else wrong++;if(!examples[k])examples[k]=[i,j]})});
for(const k of ['fix','break','wrong'])el(k).onclick=()=>jump(...examples[k]);el('who').onchange=e=>{index=+e.target.value;draw()};
el('conclusion').textContent=`八例后，快写相对冻结改答 ${changed} 次。其中 ${fixes} 次改对、${breaks} 次改错、${wrong} 次换成另一个错答。将所有回执类别循环加一后，${same}/256 个最终答案没有变化。`;
jump(...examples.fix);
</script></html>'''


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    cli.add_argument('--out',type=Path,default=Path('SPORA-1199.html'))
    args=cli.parse_args()
    raw=json.dumps(payload(args.results),allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    with args.out.open('x',encoding='utf-8',newline='\n') as f:f.write(PAGE.replace('__JSON__',raw))
    print(args.out.resolve())
