"""Post-hoc finite expectations under the T1191 fair-bit generators. No model fitting."""
def exact(arm,method):
    # Independently average over every sequence of three public probe outcomes.
    from itertools import product
    from fractions import Fraction as F
    def prob(t):
        return {'same':F(1),'opposite':F(0),'noisySame':F(17,20),'noisyOpp':F(3,20),
                'switch':F(int(t<8)),'iid':F(1,2)}[arm]
    risks=F(0);mass=F(0)
    for signs in product([-1,1],repeat=3):
        likelihood=F(1);risk=F(3,2);w=F(0)
        for t in range(16):
            i=t//5
            if t in (0,5,10):
                likelihood*=prob(t) if signs[i]>0 else 1-prob(t)
                w=(w+3*signs[i])/4
            elif t not in (1,6,11):
                n=min(i+1,3)
                coeff={'last':signs[n-1],'count':F(sum(signs[:n]),n+1),'delta':w}[method]
                if abs(coeff)<=F(27,50):risk+=F(1,4)
                else:risk+=F(27,200)+(1-prob(t) if coeff>0 else prob(t))/2
        risks+=likelihood*risk;mass+=likelihood
    assert mass==1
    return float(risks)




def perfect_cost_floor():
    """Excess under the independent arm if both deterministic relations are solved optimally."""
    from fractions import Fraction as F
    return sum(n*F(27,200)*F(2,2**i) for i,n in enumerate((3,3,4),1))


if __name__=='__main__':
    assert exact('same','delta')==exact('opposite','delta')==2.85
    assert exact('switch','delta')==4.31
    assert exact('iid','last')==5.35
    assert float(perfect_cost_floor())==.7425
    print('arm delta last count')
    for arm in ('same','opposite','noisySame','noisyOpp','switch','iid'):
        print(arm,*(exact(arm,m) for m in ('delta','last','count')))
    print('iid excess floor conditional on perfect pure performance',float(perfect_cost_floor()))
