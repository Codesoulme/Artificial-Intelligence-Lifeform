"""Parse a batch of questions without teaching data, outcomes or world coordinates."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extend288_1429'))
from learner import public, select

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    w,vocab,_ = public(json.loads(sys.stdin.buffer.readline()))
    for line in sys.stdin.buffer:
        print(json.dumps([select(q,w,vocab) for q in json.loads(line)]),flush=True)
