"""Ordered two-boat odds, independent of legacy unordered fields."""
import math
import re
from itertools import permutations
from race_pages import grid

EXPECTED={f"{a}-{b}" for a,b in permutations(range(1,7),2)}

def parse_ordered(doc):
    label=doc.find("span",class_="title7_mainLabel",string=lambda x:x and x.strip()=="2連単オッズ")
    if label is None:raise ValueError("missing exact 2連単オッズ heading")
    table=label.find_next("table")
    if table is None:raise ValueError("missing ordered table")
    result={}
    for row in grid(table):
        if len(row)!=12:continue
        for a in range(1,7):
            other,value=row[(a-1)*2:a*2]
            if not re.fullmatch("[1-6]",other) or int(other)==a:continue
            key=f"{a}-{other}"
            raw=value.replace(",","").strip()
            if re.fullmatch(r"\d+(?:\.\d+)?",raw):
                number=float(raw)
                quote=number if math.isfinite(number) and number>0 else None
            elif raw in ("","-","--","–","—","欠場","返還"):
                quote=None
            else:continue
            if key in result:raise ValueError("duplicate ordered combination "+key)
            result[key]=quote
    if set(result)!=EXPECTED:
        raise ValueError("incomplete ordered matrix: "+str(len(result))+"/30")
    return result


def exacta_observation(doc):
    try:
        odds=parse_ordered(doc)
    except ValueError as exc:
        return dict(status='missing',expected_quotes=30,valid_quotes=0,reason=str(exc),matrix_complete=False)
    n=sum(v is not None for v in odds.values())
    return dict(status='saved' if n==30 else 'partial' if n else 'unavailable',odds=odds,
                expected_quotes=30,valid_quotes=n,matrix_complete=True,
                missing_combinations=sorted(k for k,v in odds.items() if v is None))
