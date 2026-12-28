"""Task-agnostic decisions on finite families of precomputed predictions."""
from collections import Counter


def choose(matrix):
    def cost(i):
        sizes=Counter(matrix[i]).values()
        return max(sizes),sum(z*z for z in sizes),i
    return min(range(len(matrix)),key=cost)


def update(prior,answers,received,value=None):
    if not received:
        return list(prior)
    return [r for r,a in zip(prior,answers,strict=True) if a==value]


def resolve(values):
    if not values or len(set(values))!=1:
        return None,False
    return values[0],True
