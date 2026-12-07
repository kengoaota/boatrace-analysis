import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from model.exhibition14_features import base_features,extra,VERSION
from model.exhibition14_dual import predict,settle_trio
from model.trifecta import settle
b={i:(4000+i,'A1',6.,5.,35.,36.) for i in range(1,7)}
assert base_features(b,1).shape==(6,159)
assert extra(np.full((1,6),6.8),np.zeros((1,6,5))).shape==(1,6,14)
p=predict(b,1,{'boats':[{'boat':i,'exhibition_time':6.8} for i in range(1,7)]},({'weights':np.zeros((3,173)).tolist(),'training_end':'2026-06-30'},{'rider':{},'local':{},'history_through':'2026-12-06'},'test'))
assert p['trifecta']=='1-2-3' and p['trio']=='1-2-3'
assert abs(p['trifecta_probability']-1/120)<1e-12 and abs(p['trio_probability']-1/20)<1e-12
r={'status':'confirmed','tables':[[['勝式','組番','払戻金'],['3連単','2 - 1 - 3','¥720'],['3連複','1 = 2 = 3','¥230']]]}
assert settle('1-2-3',r)==(0,0,0) and settle_trio('1-2-3',r)==(230,1,0)
assert settle_trio('1-2-4',r)==(0,0,0)
assert settle_trio('1-2-3',{'status':'cancelled'})==(100,0,1)
print('exhibition14 feature and dual settlement checks passed')
