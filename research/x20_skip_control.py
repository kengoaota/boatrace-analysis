"""Separate research controls. Pass pre-decision data only. No change to bets."""
from math import isfinite
from itertools import permutations
from functools import lru_cache

@lru_cache(maxsize=1)
def tickets():
    return frozenset(''.join(v) for v in permutations('123456',3))

def tail(book):
    """Fraction of normalized inverse odds in the >=30x tail; not a payout forecast."""
    if not book or book.keys()!=tickets():return None
    if not all(isfinite(v) and v>=1 for v in book.values()):return None
    return sum(1/v for v in book.values() if v>=30)/sum(1/v for v in book.values())

def flags(w,c,m):
    # Only make a comparison if all inputs to the particular rule are present.
    active=w is not None and w>=.55
    return dict(original=active,entry=c is not None and c>=.55,
        market=m is not None and m>=.55,
        confirm=active and m is not None and m>=.55,
        agreement=active and c is not None and c>=.55,
        either=active or (m is not None and m>=.55),
        fallback=active or (w is None and m is not None and m>=.55))
