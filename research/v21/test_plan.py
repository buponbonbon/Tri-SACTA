from itertools import combinations,product
import unittest
import numpy as np
from plan import expected_savings, dispatch, Design
from quota import select, quota


class TestPlan(unittest.TestCase):
    def test_every_tape(self):
        for n in range(2,7):
            tapes = np.asarray(list(product((False,True),repeat=n)))
            for b in range(1,n):
                samples = [np.isin(np.arange(n),idx) for idx in combinations(range(n),b)]
                for m in range(n-b+1):
                    q = quota(n,b,m,True,.45)
                    for tape in tapes:
                        counts = [select(np.arange(n),s,tape,m,True,.45)[1]['skipped']
                                  for s in samples]
                        self.assertAlmostEqual(np.mean(counts),expected_savings(tape,b,m,q))

    def test_unique_reads(self):
        for reuse in (True,False):
            visited=set()
            def oracle(ix):
                self.assertFalse(visited.intersection(ix))
                visited.update(ix)
                return ix%2
            output,cost=dispatch(Design("test",305,80,reuse),np.arange(600),
                                 np.zeros(600,int),oracle,np.random.default_rng(11))
            self.assertEqual(cost,len(visited))
            np.testing.assert_array_equal(output[305:],np.arange(305,600)%2)

class TestSharpBound(unittest.TestCase):
    def test_randomized_zero_hit(self):
        from fractions import Fraction
        from math import comb
        from ceiling import ceiling
        for n in range(1,10):
            for m in range(n):
                for alpha in [Fraction(1,20),Fraction(1,3),Fraction(3,4)]:
                    low,w=ceiling(n,m,alpha)
                    self.assertTrue(0<=w<=1)
                    self.assertEqual((1-w)*comb(low,m+1)+w*comb(low+1,m+1),
                                     alpha*comb(n,m+1))
                    for errors in range(m+1,n+1):
                        chance=0
                        for size,weight in ((low,1-w),(low+1,w)):
                            misses=sum(set(range(errors)).issubset(subset)
                                       for subset in combinations(range(n),size))
                            chance+=weight*Fraction(misses,comb(n,size))
                        self.assertLessEqual(chance,alpha)

    def test_saturated_cohort(self):
        from ceiling import ceiling
        low,w=ceiling(2438,48)
        self.assertEqual(low,2294)
        self.assertLess(100*(low+w)/2438,89.35+5)
