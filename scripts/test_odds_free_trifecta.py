import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from model.odds_free_trifecta import pick,validate
from model.runtime import ORDERS
q=np.zeros(120);q[ORDERS.index((4,2,1))]=.6;q[ORDERS.index((2,4,1))]=.4
p=pick(q)
assert p["combination"]=="4-2-1" and p["trio_combination"]=="1-2-4"
assert abs(p["probability"]-.6)<1e-9
try:validate(np.ones(120))
except ValueError:pass
else:raise AssertionError("unnormalized probabilities accepted")
print("odds-free native order contract passed")
