"""Reproduce delayed revision and chosen-question training on synthetic streams."""
import sys
from pathlib import Path
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME))
from reproduce import argparse,json,np
import lag1145,query1146,learn1147,context1148,carry1149


def data(name):return json.loads((HOME/name).read_bytes())


def load(name):
    return {k:{j:np.asarray(x) for j,x in p.items()} for k,p in data(name).items()}


def reproduce(study,train=False):
    expected=data(f'report_{study}.json');assert len(expected)==3
    for i,ref in enumerate(expected):
        dual=load(f'time_weights{i}.json')
        if study in (1148,1149):
            base=load(f'asked_weights{i}.json');bank=load(f'context_weights{i}.json')
            if study==1148:
                if train:
                    fresh,_=context1148.train(i,base['mix'])
                    for name,w in fresh.items():
                        for k,b in w.items():np.testing.assert_allclose(b,bank[name][k],atol=1e-8,rtol=1e-8)
                    bank=fresh
                row=context1148.evaluate(i,bank,base,check=True)
            else:row=carry1149.evaluate(i,bank,check=True)
        elif study==1147:
            bank=load(f'asked_weights{i}.json')
            if train:
                fresh,details=learn1147.train(i)
                for name,w in fresh.items():
                    for k,b in w.items():np.testing.assert_allclose(b,bank[name][k],atol=1e-8,rtol=1e-8)
                bank=fresh
            row=learn1147.evaluate(i,bank,dual,check=True)
        else:
            module=lag1145 if study==1145 else query1146
            row=module.evaluate(i,dual,check=True)
        assert row==ref,(study,i)
    print(f'T{study} matched all {12 if study==1149 else 30} seed/condition pairs. Research criteria met: {all(x["passed"] for x in expected)}')


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('--study',type=int,choices=(1145,1146,1147,1148,1149));cli.add_argument('--train',action='store_true')
    args=cli.parse_args()
    if args.train and args.study not in (None,1147,1148):cli.error('Only T1147 and T1148 train new parameters')
    for study in ([args.study] if args.study else [1145,1146,1147,1148,1149]):reproduce(study,args.train)
