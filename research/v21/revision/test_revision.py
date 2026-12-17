import unittest
import numpy as np
from itertools import product
from math import comb
from weighted import frontier
from split_audit import REGION_ALPHA, minimal_budgets
from quota import exact_risk


class TestRevision(unittest.TestCase):
    def test_frontier_satisfies_every_error_allocation(self):
        sizes, m, alpha = [4,3], 2, .2
        result=frontier(sizes,[1,4],m,alpha)
        for i,j in product(range(5),range(4)):
            if i+j<=m:
                continue
            prob=sum(row["probability"]*comb(row["unpaid"][0],i)*
                     comb(row["unpaid"][1],j)/comb(4,i)/comb(3,j)
                     for row in result["mixture"])
            self.assertLessEqual(prob,alpha+1e-9)

    def test_equal_price_matches_count_ceiling(self):
        data = frontier([12,8],[2,2],2)
        self.assertAlmostEqual(data["uniform_fraction"],data["price_fraction"])

    def test_risk_product(self):
        for limit in (4,10,16):
            for budget, _ in minimal_budgets(111,limit,50):
                for total in (limit+1,30,111):
                    risk=exact_risk(111,budget,limit,total,True,REGION_ALPHA)
                    self.assertLessEqual(1-(1-risk)**2,.05+1e-12)

    def test_anchor_policy_all_binary_tapes(self):
        from anchor import frontier
        from ceiling import ceiling
        from itertools import combinations
        data=frontier(7,3,1,.2)
        anchor=np.array([0,0,0,0,1,1,1])
        for tape_tuple in product((0,1),repeat=7):
            tape=np.array(tape_tuple)
            probability=0.
            for row in data["mixture"]:
                sets_a=list(combinations(range(4),row["unpaid_agree"]))
                sets_d=list(combinations(range(4,7),row["unpaid_disagree"]))
                for sa,sd in product(sets_a,sets_d):
                    outside=np.isin(np.arange(7),sa+sd,invert=True)
                    if np.all(tape[outside]==anchor[outside]) and tape[~outside].sum()>1:
                        probability+=row["probability"]/(len(sets_a)*len(sets_d))
            self.assertLessEqual(probability,.2+1e-9)
        k,w=ceiling(7,1)
        self.assertAlmostEqual(frontier(7,0,1,.05)["saved"],float(k+w))

    def test_compressed_lp_matches_all_unpaid_subsets(self):
        from anchor import frontier
        from scipy.optimize import linprog
        from itertools import combinations
        n, d, m = 6, 2, 1
        alpha = .17
        agreement, discrepancy = set(range(n-d)),set(range(n-d,n))
        subsets = [set(k) for size in range(n+1) for k in combinations(range(n),size)]
        constraints = [
            [int(set(t)<=u and len(discrepancy & u)+size>m) for u in subsets]
            for size in range(m+2) for t in combinations(sorted(agreement),size)
        ]
        value = np.array([len(u&agreement)+4*len(u&discrepancy) for u in subsets])
        direct = linprog(-value,A_ub=constraints,b_ub=np.full(len(constraints),alpha),
                         A_eq=np.ones((1,len(subsets))),b_eq=[1],method="highs")
        self.assertTrue(direct.success)
        self.assertAlmostEqual(-direct.fun,frontier(n,d,m,alpha,(1,4))["saved"])
