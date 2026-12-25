"""Make an offline reader for the archived two-process demo. No model code is executed."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def extract(root):
    demo = read(root / 'demo.json')
    audit = read(root / 'audit.json')
    key = str(demo['seed'])
    person = read(root / 'life1.json.gz')[key]
    frames = person['traces']['bitmap']['frames']
    resumed = read(root / 'resume1.json.gz')[key]['traces']['bitmap']['frames']
    assert len(frames) == 23 and frames[11:] == resumed
    assert frames[11]['snapshot'] == read(root / 'pending.json')
    course = person['course']
    report = audit['people'][key]['modes']['bitmap']
    trace = []
    for n, (f, shown) in enumerate(zip(frames, demo['frames'], strict=True)):
        snap = f['snapshot']
        body = snap['body']
        encoded = json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        assert hashlib.sha256(encoded).hexdigest() == snap['sha256'] == shown['sha256']
        assert all(f[k] == shown[k] for k in ('raw', 'rules', 'shown', 'action', 'name'))
        assert body['relation']['model'] == audit['model']
        state = body['memory']['body']['state']
        keys = course['keys']
        addresses = [state['places'][k] for k in keys]
        changed = [keys[i] for i, row in enumerate(addresses) if n and row != trace[-1]['rows'][i]]
        assert sorted(changed) == report['edits'][n]
        t = body['step']
        receipt = f['name'] == 'receipt'
        plan = f['action']['plan'] if receipt else body['request']
        checked = plan['check'] if plan else []
        messages = []
        if plan:
            for j in (0, 1):
                idx = 2*t+j
                status = '未查'
                if j in checked:
                    status = '等待回执' if not receipt else ('支持更正' if f['action']['answers'][checked.index(j)] else '否定更正')
                messages.append([idx, plan['pair'][j], plan['claims'][j], status])
        trace.append(dict(name=f['name'], step=t, hash=snap['sha256'], rows=addresses,
                          gate=state['gate'], changed=changed, shown=f['shown'], raw=f['raw'],
                          count=len(body['unseen']), messages=messages, pending=len(body['pending']),
                          rules=f['rules'], left=body['relation']['left']))
    return dict(seed=key, course=course, trace=trace, model=audit['model'],
                score={k:report[k] for k in ('novel','retained','missed','wrong','paused','preserved','revised')})


PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>SPORA · 个体 274001 连续经历</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1060px;padding:32px 22px 48px;background:#f5f5f0;color:#203837;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif}header,.controls,.line{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;color:#176658;font-weight:650;letter-spacing:1px}h1{font-size:clamp(24px,4vw,36px);margin:18px 0 6px}h2{font-size:18px;margin:0 0 10px}p{margin:8px 0}small,footer,.sub{font-size:14px;color:#526764}article,section{background:white;border:1px solid #d6e0db;padding:20px;border-radius:14px;margin:16px 0}nav{margin:16px 0 4px}button{cursor:pointer;color:#154d44;background:#f2f8f5;border:1px solid #bdcec7;border-radius:8px;padding:8px 12px;font:inherit}button:hover,button:focus-visible,button[aria-pressed=true]{background:#17594d;color:white}button:disabled{opacity:.48;cursor:default}input{flex:1;min-width:100px;accent-color:#176658}#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(59px,1fr));gap:6px;margin:16px 0}#grid button{padding:4px 2px;display:flex;flex-direction:column;align-items:center}#grid span{font-size:12px}#grid .hold{background:#fff3da;color:#714019}#grid .change{box-shadow:inset 0 -4px #31a482}#grid button[aria-pressed=true]{outline:2px solid #125a50;outline-offset:1px}.note{background:#edf6f2;padding:10px 14px;border-radius:9px}.num,code{font-family:Consolas,monospace;overflow-wrap:anywhere}details{margin-top:14px}summary{cursor:pointer;color:#176658}footer{border-top:1px solid #c8d8d0;padding-top:14px}#msgs p{padding:6px 0;border-top:1px solid #e5eae7}#detail{overflow-wrap:anywhere} @media(max-width:550px){body{padding:18px 12px}article,section{padding:12px}nav button{font-size:14px}.controls button{padding:7px}}
</style><header><span>SPORA CORE　/　T1196</span><span>离线实录 · 274001</span></header>
<h1>旧答案被质疑后，个体做了什么？</h1>
<p class="sub">同一个体的 23 帧存档。第九步选定两项后，原工作进程退出。新进程恢复同一份状态，再接收回执。</p>
<nav class="line" id="jumps"></nav>
<article><div class="controls"><button id="back">上一步</button><input type="range" id="slider" min="0" max="22" value="12" aria-label="时间线"><button id="next">下一步</button></div>
<h2 id="title" aria-live="polite"></h2><div id="msgs"></div><p id="counts" class="sub"></p></article>
<section><h2>方向记忆</h2><p class="sub">上行是地址，下行是对外回答。绿色底线标记参数改变，浅黄表示暂停。点击任一地址查看实际权重。</p><div id="grid"></div><div class="note" id="detail"></div>
<details><summary>查看组合权重与状态指纹</summary><div id="state"></div></details></section>
<section><h2>这条经历的最终结果</h2><p id="score"></p><p class="sub">未查的真实更正均计漏改，暂停仍算漏改。补查另外使用 16 份回执。此处只展示第二个体，不能代表整组。</p></section>
<footer>模拟环境提供冲突、来源和可靠回执。外部控制器选题、等待和暂停，写入函数计算局部更新。四层主干读取方向，独立小网络负责组合。此页只读存档，不会训练或联网。</footer>
<script>
const data=__PAYLOAD__, el=k=>document.getElementById(k), frames=data.trace, keys=data.course.keys;
let at=12, selected=16;
const names={birth:'创建个体',rules:'教基础规律，测未教组合',teach:'学习 36 个地址',waiting:'第 9 步 · 保存并退出',settle:'额外补查 16 项',continue:'学习两个新址',revise:'再改两处方向'};
const note={birth:'公开种子重建共享底座，个人记忆尚未写入。',rules:'用 96 个例子学习后，测 32 道新题。',teach:'复测组合，同时保留 4 个不会被质疑的旧址。',waiting:'此帧的两条回答均未送达。下一帧来自新工作进程。',settle:'预算外逐项核对先前未查的候选，并解除暂停。',continue:'向地址 78 和 52 写入新方向。',revise:'更新两个新方向，再检查最初的 36 个地址。'};
const show=v=>v===-2?'暂停':v===-1?'未知':String(v);
function jump(n){at=Math.max(0,Math.min(22,n));const f=frames[at];if(f.messages.length)selected=f.messages[0][0];else if(at>=21)selected=36;else if(at===20)selected=3;draw()}
function draw(){const f=frames[at],prev=frames[Math.max(0,at-1)];el('slider').value=at;el('back').disabled=at===0;el('next').disabled=at===22;
 el('title').textContent=`${at+1} / 23　${names[f.name]||('第 '+(f.step+1)+' 步 · '+(at===12?'恢复并核实':'处理冲突'))}`;
 el('msgs').replaceChildren();const add=(parent,text)=>{let p=document.createElement('p');p.textContent=text;el(parent).append(p)};
 if(note[f.name])add('msgs',note[f.name]);for(const [idx,origin,claim,status] of f.messages)add('msgs',`来源 ${origin}　地址 ${keys[idx]}　旧答 ${prev.raw[idx]} → 候选 ${claim}　${status}　对外回答 ${show(f.shown[idx])}`);
 el('counts').textContent=`暂停 ${f.pending} 项　尚未补查 ${f.count} 项　本帧方向参数改变 ${f.changed.length} 行`;
 el('grid').replaceChildren();keys.forEach((key,i)=>{let b=document.createElement('button'),s=document.createElement('span'),v=document.createElement('b');s.textContent='址 '+key;v.textContent=show(f.shown[i]);b.append(s,v);b.setAttribute('aria-pressed',i===selected);if(f.shown[i]===-2)b.classList.add('hold');if(f.changed.includes(key))b.classList.add('change');b.onclick=()=>{selected=i;draw();el('grid').children[i].focus()};el('grid').append(b)});
 const fmt=a=>a.map(x=>x.toFixed(6)).join('，');el('detail').replaceChildren();add('detail',`地址 ${keys[selected]}　原始读数 ${show(f.raw[selected])}　对外回答 ${show(f.shown[selected])}`);add('detail','上一帧　'+(at?fmt(prev.rows[selected]):'无'));add('detail','当前帧　'+fmt(f.rows[selected]));
 el('state').replaceChildren();add('state','组合网络　'+fmt(f.gate));add('state','32 题读出　'+f.rules.join(' '));add('state','状态 SHA-256　'+f.hash);add('state','控制器 SHA-256　'+data.model);el('state').className='num';
}
for(const [n,title] of [[0,'创建'],[1,'新题'],[2,'方向'],[11,'退出'],[12,'恢复'],[19,'预算用尽'],[20,'补查'],[22,'再学习']]){let b=document.createElement('button');b.textContent=title;b.onclick=()=>jump(n);el('jumps').append(b)}
const s=data.score;el('score').textContent=`新题最低保留 ${s.retained}/32。预算内暂停 ${s.paused} 项，错用 ${s.wrong} 次，漏改 ${s.missed} 条。补查并继续学习后，原址答对 ${s.preserved}/36，再改答对 ${s.revised}/2。`;
el('slider').oninput=e=>jump(+e.target.value);el('back').onclick=()=>jump(at-1);el('next').onclick=()=>jump(at+1);jump(12);
</script></html>'''


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'results')
    cli.add_argument('--out', type=Path, default=Path('SPORA-1196.html'))
    args = cli.parse_args()
    data = json.dumps(extract(args.results), separators=(',', ':')).replace('<', r'\u003c')
    with args.out.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(PAGE.replace('__PAYLOAD__', data))
    print(args.out.resolve())
