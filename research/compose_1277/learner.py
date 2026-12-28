"""Build adaptive membership questions without access to gold responses."""
def build(matrix):
    # For a given prediction column subset, identical yes/no partitions can
    # never improve the tie-break over the first proposal yielding that split.
    size=len(matrix[0])
    all_bits=(1<<size)-1
    options={}
    for i,row in enumerate(matrix):
        for label in range(4):
            bits=sum(1<<j for j,v in enumerate(row) if label==v)
            if 0<bits<all_bits:
                options.setdefault(bits,(i,label))

    def branch(bits):
        kept=[j for j in range(size) if (bits>>j)&1]
        best=None
        for mask,(i,label) in options.items():
            yes=bits&mask
            if yes and yes!=bits:
                rank=(-min(yes.bit_count(),(bits^yes).bit_count()),i,label,yes)
                if best is None or rank<best:
                    best=rank
        if best is None:
            return dict(kept=kept)
        _,i,value,yes=best
        return dict(kept=kept,query=[i,value],yes=branch(yes),no=branch(bits^yes))
    return branch(all_bits)


def ask(tree,feedback):
    trace=[]
    while 'query' in tree:
        i,label=tree['query']
        received=feedback(i,label)
        trace.append([i,label,received])
        tree=tree['yes' if received else 'no']
    return dict(trace=trace,kept=tree['kept'])
