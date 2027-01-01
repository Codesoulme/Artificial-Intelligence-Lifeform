"""Small resource supervisor: one job per call, 384 MiB tree RSS and 180 s wall limits, 25 ms samples."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import psutil

CAP_BYTES = 384*1024*1024
CAP_SECONDS = 180.0
INTERVAL = 0.025
SUPERVISOR = 'monitored-launch-1427-psutil-25ms'
THREADS = ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS')


def tree(root):
    try:
        return [root]+root.children(recursive=True)
    except psutil.Error:
        return [root]


def stop(procs):
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass


def main():
    dest,name,*command = sys.argv[1:]
    env = dict(os.environ)
    for key in THREADS:
        env[key] = '1'
    start = time.perf_counter()
    proc = subprocess.Popen(command,env=env,creationflags=0x4000)
    root = psutil.Process(proc.pid)
    peak,gap,last,error,cpu = 0,0.0,start,None,None
    while proc.poll() is None:
        now = time.perf_counter()
        gap = max(gap,(now-last)*1000)
        last = now
        procs = tree(root)
        rss = 0
        for p in procs:
            try:
                rss += p.memory_info().rss
            except psutil.Error:
                pass
        try:
            t = root.cpu_times()
            total = t.user+t.system+t.children_user+t.children_system
            for p in procs[1:]:
                try:
                    ct = p.cpu_times()
                    total += ct.user+ct.system
                except psutil.Error:
                    pass
            cpu = max(cpu or 0.,total)
        except psutil.Error:
            pass
        peak = max(peak,rss)
        if rss>CAP_BYTES:
            error = 'rss-cap'
            stop(procs)
            break
        if now-start>CAP_SECONDS:
            error = 'wall-cap'
            stop(procs)
            break
        time.sleep(INTERVAL)
    code = proc.wait()
    wall = time.perf_counter()-start
    if error is None and code!=0:
        error = f'exit-{code}'
    record = dict(name=name,attempt='a',supervisor=SUPERVISOR,wall=wall,cpu=cpu,
                  gap_ms=gap,job_peak_bytes=peak,error=error)
    path = Path(dest)/'resources.json'
    entries = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
    entries.append(record)
    path.write_text(json.dumps(entries,indent=2)+'\n',encoding='utf8')
    print(f'{name}: wall={wall:.2f}s cpu={cpu} peak={peak/2**20:.1f}MiB gap={gap:.1f}ms error={error}')
    if error is not None:
        raise SystemExit(1)


if __name__=='__main__':
    main()
