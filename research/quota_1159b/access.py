from task import *
def pins():
    d=R/'transfer_460/evidence';p=d/'lock.json';assert meter.sha(p)==read(d/'prepare.json')['outputs']['lock.json']=='4e01a8923c5a8098ac53b73b3b32ca86976a80a3066f7c4dc6c1a81c8300da79';return read(p)

def corelib():
    from types import SimpleNamespace
    sys.path.insert(0,str(R/'concurrent_372'))
    import run372 as foundation
    folders=('ask_412','bridge_414','retry_415b','joint_416','rawcore_423','revision_435','relation_436','pairwise_437','alias_438','repair_440')
    sys.path[:0]=[str(R/f) for f in folders]
    import repair440
    lib=SimpleNamespace(U=foundation.U,F=foundation.F,arrays=foundation.arrays,alg=repair440)
    assert meter.budget()==32
    table=pins();n=0
    for mod in tuple(sys.modules.values()):
        if not getattr(mod,'__file__',None):continue
        p=Path(mod.__file__).resolve()
        if p.is_relative_to(L) and p.is_file() and p.relative_to(L).as_posix() in table:
            assert meter.sha(p)==table[p.relative_to(L).as_posix()];n+=1
    assert n>50 and lib.U==R/'abstain_371/evidence' and lib.F==R/'freshwrite_333/evidence'
    return lib

def tick():
    if any(signal(d/'STOP') for d in (H,D,L,R)):raise RuntimeError('stop')
