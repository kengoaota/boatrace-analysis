"""Independent odds-free ordered reference variants. Never overwrite exact-8 records."""
from datetime import datetime,timedelta
from functools import lru_cache
import numpy as np
from .runtime import JST,read,write_json,assets,features,boat_data,ordered_probabilities,ORDERS,GROUP,KEYS,winning
from .preview_policy import select_preview
from .trifecta import settle

POLICY="odds-free-native-order-v1"
MODES=("current","previous","new","quant_fixed","quant_weekly")
NAMES={"current":"v0.3-fixed-AB-odds-free-v1","previous":"v0.3-E-AB-odds-free-v1"}

def validate(q):
    q=np.asarray(q,dtype=float)
    if q.shape!=(120,) or not np.isfinite(q).all() or (q<0).any() or not np.isclose(q.sum(),1):
        raise ValueError("invalid native order probabilities")
    return q

def pick(q):
    q=validate(q)
    p=q@GROUP
    j=int(p.argmax()); i=int(np.flatnonzero(GROUP[:,j])[q[GROUP[:,j]>0].argmax()])
    return dict(combination="-".join(map(str,ORDERS[i])),probability=float(q[i]),trio_combination=KEYS[j],trio_probability=float(p[j]))

@lru_cache(maxsize=128)
def prior_weights(parent,day,venue):
    scores=[]
    for age in range(1,8):
        root=parent/(day-timedelta(days=age)).isoformat()
        for f in (root/"odds_free_trifecta").glob(f"{venue:02}-*/*.json"):
            try:
                p=read(f,{});result=read(root/"results"/(f.parent.name+".json"),{})
                if p.get("policy")!=POLICY or p.get("history_status")!="prior_day" or result.get("status")!="confirmed":continue
                calc=datetime.fromisoformat(p["calculated_at"]);cut=datetime.fromisoformat(p["cutoff"]);done=datetime.fromisoformat(result["fetched_at"])
                if not calc<cut<=done or done.astimezone(JST).date()>=day:continue
                match=winning(result)
                if not match:continue
                ix=KEYS.index(match[0]);q=np.array(p["expert_trio_probabilities"])
                if q.shape!=(2,20) or not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(axis=1),1):continue
                scores.append(np.log(np.maximum(q[:,ix],1e-12)))
            except (OSError,ValueError,KeyError,TypeError):continue
    logw=5*np.sum(scores,axis=0)/(len(scores)+10) if scores else np.zeros(2)
    w=np.exp(logw-logw.max())
    return w/w.sum(),len(scores)

def save(root,key,entry,records,cutoff,history,through,now,clock=lambda:datetime.now(JST)):
    path=root/"odds_free_trifecta"/key/f"{cutoff:%H%M}.json"
    if path.exists():return read(path)
    if not through or through>=cutoff.strftime("%Y%m%d") or now>=cutoff or entry.get("status")!="saved":return None
    at=datetime.fromisoformat(entry["fetched_at"])
    if at.tzinfo is None or not at<=now<cutoff or at.astimezone(JST).date()!=cutoff.date():return None
    preview=select_preview(records,cutoff,now)
    if not preview:return None
    venue,race=map(int,key.split("-"))
    boats=boat_data(entry)
    if len({v[0] for v in boats.values()})!=6:return None
    ba,_,full=features(boats,venue,history,preview["preview"],(0,0,None))
    w,_,rules,_=assets()
    a=validate(ordered_probabilities(ba,w["odds_base_global"]))
    b=validate(ordered_probabilities(full,w["odds_full_global"]))
    rule=rules.get(venue,{}).get("mixed")
    # C/D market-corrected experts cannot be evaluated without odds.
    # Explicit new variant maps C->A, D->B; no claim of identical predictions.
    fixed=0 if rule and rule["type"]=="base" else 1
    weight,n=prior_weights(root.parent,cutoff.date(),venue)
    methods={m:dict(combination=None,reason="exact odds-free native adapter not available") for m in MODES}
    for m,q in [("current",[a,b][fixed]),("previous",weight[0]*a+weight[1]*b)]:
        methods[m]=dict(model=NAMES[m],**pick(q),decision="virtual_only")
    calculated=clock()
    if not now<=calculated<cutoff:return None
    p=dict(key=key,policy=POLICY,cutoff=cutoff.isoformat(),calculated_at=calculated.isoformat(),
           entry_at=at.isoformat(),exhibition_at=preview["fetched_at"],history_through=through,
           history_status="prior_day" if through==(cutoff-timedelta(days=1)).strftime("%Y%m%d") else "stale_reference",
           odds_used=False,virtual_only=True,methods=methods,fixed_expert="AB"[fixed],
           weights=weight.tolist(),weight_observations=n,expert_trio_probabilities=[(a@GROUP).tolist(),(b@GROUP).tolist()])
    write_json(path,p)
    return p

def publish(root,races):
    latest=[];rows=[]
    for key,r in races.items():
        try:
            cut=datetime.fromisoformat(f'{root.name}T{r["deadline_jst"]}:00+09:00')
        except (ValueError,KeyError,TypeError):continue
        p=read(root/"odds_free_trifecta"/key/f"{cut:%H%M}.json",{})
        if not p:
            latest.append(dict(key=key,cutoff=cut.isoformat(),status="unavailable" if datetime.now(JST)>=cut else "pending",reason="verified entry/exhibition/history or worker pending"));continue
        latest.append(p)
        result=read(root/"results"/f"{key}.json",{})
        try:
            calc=datetime.fromisoformat(p["calculated_at"])
            if p["policy"]!=POLICY or p["cutoff"]!=cut.isoformat() or not max(datetime.fromisoformat(p["entry_at"]),datetime.fromisoformat(p["exhibition_at"]))<=calc<cut<=datetime.fromisoformat(result["fetched_at"]):continue
            for mode,m in p["methods"].items():
                if not m.get("combination"):continue
                outcome=settle(m["combination"],result)
                if outcome is None:continue
                paid,hit,refund=outcome
                rows.append(dict(key=key,mode=mode,combination=m["combination"],stake=100,revenue=paid,hit=hit,refund=refund,provisional=p["history_status"]!="prior_day"))
        except (ValueError,KeyError,TypeError):continue
    def metrics(a):
        n=len(a);paid=sum(x["revenue"] for x in a)
        return dict(n=n,stake=n*100,revenue=paid,profit=paid-n*100,hits=sum(x["hit"] for x in a),roi=paid/n if n else None)
    total={m:metrics([x for x in rows if x["mode"]==m and not x["provisional"]]) for m in MODES}
    provisional={m:metrics([x for x in rows if x["mode"]==m and x["provisional"]]) for m in MODES}
    venue={v:{m:metrics([x for x in rows if x["key"][:2]==v and x["mode"]==m and not x["provisional"]]) for m in MODES} for v in sorted({x["key"][:2] for x in rows})}
    for name,data in [("odds_free_trifecta_latest.json",dict(date=root.name,policy=POLICY,virtual_only=True,races=sorted(latest,key=lambda x:(x["cutoff"],x["key"])))),("odds_free_trifecta_backtest_day.json",dict(date=root.name,policy=POLICY,virtual_only=True,metrics=total,provisional_metrics=provisional,venue=venue,races=rows))]:
        path=root/name
        if read(path)!=data:write_json(path,data)
