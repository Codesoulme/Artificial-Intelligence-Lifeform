"""One delayed query per step. The policy has no access to the world key."""
import math


def classify(votes):
    return [(int(0 < sum(v) < 3), int(sum(v) >= 2)) for v in votes]


def move(level, correct):
    return min(3, level+1) if correct else max(0, level-1)


def decide(levels, pending, votes, first, policy, values):
    items = classify(votes)
    counts = [sum(row[2] == k for row in pending) for k in (0,1)]
    if policy == 'trained':
        score = [values[k][levels[k]][counts[k]] for k in (0,1)]
    elif policy == 'uncertain':
        score = [-abs(l-1.5) for l in levels]
    elif policy == 'split':
        score = [0,1]
    elif policy == 'random':
        score = [0,0]
    else:
        raise ValueError(policy)
    q = max(((first+j)%4 for j in range(4)), key=lambda j:score[items[j][0]])
    return [v ^ int(levels[k]<2) for k,v in items], q, items[q]


def scalar(theta, correct):
    return theta+2*(int(correct)-1/(1+math.exp(-theta)))


def tick(levels, pending, t, feedback, votes, first, policy, values, read, write):
    # Queue contains public query metadata only. A read after writing drives both decisions.
    assert len(pending) == min(3,t) and (feedback is None) == (t < 3)
    if feedback is not None:
        when,addr,kind,vote = pending.pop(0)
        assert (when,addr) == tuple(feedback[:2]) and t-when == 3
        new = move(levels[kind],vote == feedback[2])
        if new != levels[kind]:
            write(kind,new)
    current = read()
    pred,q,(kind,vote) = decide(current,pending,votes,first,policy,values)
    pending.append([t,q,kind,vote])
    return dict(t=t, levels=current, pred=pred, q=q, pending=[v.copy() for v in pending])
