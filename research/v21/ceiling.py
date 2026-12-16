"""Sharp upper bound for a fixed proxy under arbitrary unknown full outputs."""
from math import comb
from fractions import Fraction


def ceiling(n,limit,alpha=Fraction(1,20)):
    if not 0 <= limit < n or not 0 <= alpha <= 1:
        raise ValueError("invalid finite-batch risk specification")
    k = limit+1
    target = alpha * comb(n,k)
    low,high = limit,n
    while high-low>1:
        mid = (low+high)//2
        if comb(mid,k)<=target:
            low=mid
        else:
            high=mid
    weight = (target-comb(low,k))/comb(low,k-1)
    return low,weight
