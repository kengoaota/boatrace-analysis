"""Read-only X20 research bridge, using immutable G forecasts and prior-day history."""
import argparse,gzip,hashlib,json,sys
from pathlib import Path
from datetime import datetime,date,timedelta
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.research_shadow import records,entry,parse_results,put,read,summarize
from scripts import adaptive_one
from scripts.axis_eight import history_counts, select
from model.preview_policy import select_preview
from model.runtime import JST
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def timestamp(s):
    if not isinstance(s,str) or not s:raise ValueError('timestamp must be a non-empty string')
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:raise ValueError('naive timestamp')
    return t
def order_prior(raw,order):
    # Current G may be the independent six-lane third-place fallback, while
    # older G snapshots contain a native 120-order distribution. Keep both
    # formats valid without treating a missing exhibition timestamp as a
    # transport failure.
    if isinstance(raw,dict):
        values=[raw.get(str(i),raw.get(i)) for i in range(1,7)]
        if all(v is not None for v in values):raw=values
    q=np.asarray(raw,dtype=float)
    if q.shape==(6,):
        if not np.isfinite(q).all() or (q<0).any() or not np.isclose(q.sum(),1):
            raise ValueError('invalid six-lane G distribution')
        q=np.asarray([q[int(o[2])]/20 for o in order],dtype=float)
        return q,'third_place_marginal_fallback'
    if q.shape==(120,):
        if not np.isfinite(q).all() or (q<0).any() or not np.isclose(q.sum(),1):
            raise ValueError('invalid native G distribution')
        return q/q.sum(),'native_order_distribution'
    raise ValueError('unsupported G probability shape')
def st(raw):
    s=str(raw or '').strip().upper().replace('Ｆ','F')
    try:
        v=-float(s[1:]) if s.startswith('F') else float(s)
        return v if np.isfinite(v) and -.5<=v<=.5 else None
    except ValueError:return None
def extend(history,base,today,live):
    coverage={};d=base+timedelta(days=1)
    while d<today:
        root=live/str(d);sch=read(root/'schedule.json',{});rows=sch.get('races',{}) if sch.get('date')==str(d) else {}
        c={'scheduled':len(rows),'normal':0,'cancelled':0,'nonstandard':0,'missing':0,'unknown_schedule':not bool(rows)}
        for key,r in rows.items():
            try:
                cut=timestamp(f"{d}T{r['deadline_jst']}:00+09:00");v,n=map(int,key.split('-'))
                raw=read(root/'results'/f'{key}.json',{})
                if not cut<=timestamp(raw['fetched_at'])<=datetime.now(JST):raise ValueError('result timestamp')
                if raw.get('status')=='cancelled':c['cancelled']+=1;continue
                if raw.get('status')!='confirmed':raise ValueError('result not confirmed')
                parsed=parse_results(raw)
                if not parsed:c['nonstandard']+=1;continue
                b,_=entry(root,key,records(root,key,cut.strftime('%H%M')),cut-timedelta(microseconds=1))
                if not b or any(b[l][0]!=parsed[l][0] for l in range(1,7)):raise ValueError('identity not verified')
                history.append([d.toordinal(),v,n,[[l,*parsed[l]] for l in range(1,7)]])
                c['normal']+=1
            except (KeyError,ValueError,TypeError):c['missing']+=1
        coverage[str(d)]=c;d+=timedelta(days=1)
    return coverage
def exclusion_summary(q,order):
    # Only summarize the immutable forecast; no outcome information is used.
    q=np.asarray(q,dtype=float);order=np.asarray(order,dtype=int)
    if q.shape!=(120,) or order.shape!=(120,3) or not np.isfinite(q).all() or (q<0).any() or not np.isclose(q.sum(),1):raise ValueError('invalid probability distribution')
    present=(order[:,:,None]==np.arange(6)).any(1)
    absent=q@(~present).astype(float)
    ranked=sorted(range(6),key=lambda k:(-absent[k],k))
    excluded=ranked[:2];remaining=sorted(set(range(6))-set(excluded))
    from itertools import combinations
    pairs=[(a,b,float(q@(present[:,a]&present[:,b]).astype(float))) for a,b in combinations(remaining,2)]
    pairs.sort(key=lambda x:(-x[2],x[0],x[1]))
    return dict(excluded=[dict(lane=int(k+1),probability=float(absent[k])) for k in excluded],
        remaining=[int(k+1) for k in remaining],
        fixed_pairs=[dict(lanes=[int(a+1),int(b+1)],probability=p) for a,b,p in pairs],
        combinations=[''.join(str(k+1) for k in c) for c in combinations(remaining,3)],
        joint_probability=float(q@((~present[:,excluded[0]])&(~present[:,excluded[1]])).astype(float)))

def optimized_i(row, counts, key, cut):
    """Freeze the first historical order independently of the market snapshot."""
    first = select(row["exclusion24"], key[:2], counts)
    at = datetime.now(JST)
    if first and timestamp(row["calculated_at"]) <= at < cut:
        return dict(policy="x20-venue-first-v1", ticket=first["ticket"],
                    lanes=first["lanes"], calculated_at=at.isoformat(),
                    history_through=str(cut.date()-timedelta(days=1)), odds_used=False,
                    virtual_only=True)


def fixed_axis_record(row,order,counts,key,today,cut,allow_past=False):
    # A saved X20/G distribution is reused; never recompute X20 or edit its snapshot.
    if row.get("status")!="saved" or timestamp(row["cutoff"])!=cut:return None
    source_at=timestamp(row["calculated_at"])
    now=datetime.now(JST)
    if source_at>now:return None
    if allow_past:
        # Historical backfill preserves the original pre-cutoff forecast time.
        at=source_at
        if at>=cut:return None
    else:
        if now>=cut:return None
        at=now
    q=np.asarray(row["probabilities"],float)
    summary=exclusion_summary(q,order)
    axis=select(summary,key[:2],counts)
    if not axis:return None
    axis.pop("ticket")
    absent=q@(~(order[:,:,None]==np.arange(6)).any(1)).astype(float)
    axis.update(individual_top3={str(l):float(1-absent[l-1]) for l in axis["lanes"]},
        calculated_at=at.isoformat(),history_through=str(today-timedelta(days=1)),
        history_n=sum(counts[0].values()),venue_history_n=sum(counts[1][key.split("-")[0]].values()))
    return axis



def axis_snapshot_from_g(gg,order,counts,key,today,cut,source_sha,allow_past=False):
    """Persist fixed/exclusion axes from G before X20 completes."""
    # Native G uses 120 finishing orders, while fallback G can contain
    # six third-place marginals. Both are real pre-cutoff forecasts.
    q,source_mode=order_prior(gg["probabilities"],order)
    normalized=dict(gg,probabilities=q.tolist())
    axis=fixed_axis_record(normalized,order,counts,key,today,cut,allow_past=allow_past)
    if not axis:
        return None
    at=axis["calculated_at"]
    return dict(key=key,date=str(today),model="axis_from_g_fallback",
        policy="axis-save-first-v1",status="saved",virtual_only=True,
        production_eligible=False,cutoff=cut.isoformat(),calculated_at=at,
        g_calculated_at=gg.get("calculated_at"),source_sha=source_sha,
        g_source_mode=source_mode,g_odds_used=bool(gg.get("odds_used")),
        g_source_sha=gg.get("source_sha"),exclusion=exclusion_summary(q,order),
        production_fixed_axis=axis,production_axis8=axis)

# v1.5.1: adopt the validated third-boat forecast as an additional live
# output, without changing X20, existing ticket sets, or actual wagering.
# Frozen Dec 9-10 training (222 races), from research-axis-forward-third-results.
from itertools import combinations, permutations
_THIRD_PAIRS = list(combinations(range(1,7),2))
_THIRD_SETS = list(combinations(range(1,7),3))
_THIRD_ORDERS = list(permutations(range(1,7),3))
_THIRD_SID = np.array([_THIRD_SETS.index(tuple(sorted(o))) for o in _THIRD_ORDERS])
_THIRD_JOINT = [(p,e) for p in _THIRD_PAIRS for e in _THIRD_PAIRS if not set(p)&set(e)]
_THIRD_POOLS = np.array([[i for i,o in enumerate(_THIRD_ORDERS) if set(p)<=set(o) and not set(e)&set(o)] for p,e in _THIRD_JOINT])
_THIRD_MASK = np.zeros((120,90))
for _j,_pool in enumerate(_THIRD_POOLS):
    _THIRD_MASK[_pool,_j] = 1
_THIRD_CORR = np.array([[1.0817284556522722,0.9498005947214943,1.036678245610096,0.9102713774040291,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1.093372843793516,1,1,1,0.8896982378286927,1.0257073487569595,0.9849586411764921,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,0.9953519544833378,1,1,1.0533427183246031,1,1,1.0308830228909858,0.9148336262501173,1,1,1,1,1,1,1,1,1,1,1],[1,1,0.9551444034700473,1,1,1.001547974603397,1,1.073824707881449,1,0.9684499967428345,1,1,1,1,1,1,1,1,1,1],[1,1,1,0.9888364792266634,1,1,0.9879129302464016,1,1.024946690985179,0.9982146186958287,1,1,1,1,1,1,1,1,1,1],[0.980845627555909,1,1,1,1,1,1,1,1,1,1.0325253846367926,0.9979245478407448,0.9889703643792431,1,1,1,1,1,1,1],[1,0.9652810839397639,1,1,1,1,1,1,1,1,0.9731604212268342,1,1,1.0312493540748617,1.0317797735317726,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]], dtype=float)
_THIRD_POLICY = "third-boat-correction-v1.5.1"
_THIRD_TRAINING_BLOB = "0b512cf0b2619cff607cd74836284c71fa4320eb"

def third2_tickets(row, order):
    q = np.asarray(row["probabilities"], float)
    if q.shape != (120,) or not np.isfinite(q).all() or (q<0).any() or abs(q.sum()-1)>1e-6:
        raise ValueError("third2 probability distribution invalid")
    if not np.array_equal(np.asarray(order)+1,np.asarray(_THIRD_ORDERS)):
        raise ValueError("third2 order index mismatch")
    if "".join(map(str,_THIRD_ORDERS[int(q.argmax())])) != row["trifecta"].replace("-",""):
        raise ValueError("third2 forecast identity mismatch")
    j=int((q@_THIRD_MASK).argmax())
    pair, excluded=_THIRD_JOINT[j]
    pool=_THIRD_POOLS[j]
    corrected=q*_THIRD_CORR[_THIRD_PAIRS.index(pair),_THIRD_SID]
    def rank(scores):
        return ["".join(map(str,_THIRD_ORDERS[i])) for i in pool[np.argsort(-scores[pool],kind="stable")[:2]]]
    return dict(lanes=list(pair),excluded=list(excluded),baseline_tickets=rank(q),tickets=rank(corrected))

def third2_snapshot(summary, row, order, path, dest, key, rev, cut, scheduled):
    # Derive from an immutable X20 distribution only. Never create after the
    # accepted 10-minute/9-minute decision window; never overwrite a snapshot.
    if row.get("status")!="saved":
        return
    side=dest/"third2_predictions"/key/rev/"third2.json"
    try:
        if row.get("key")!=key or timestamp(row["cutoff"])!=cut or not row.get("virtual_only"):
            raise ValueError("third2 source mismatch")
        at=datetime.now(JST)
        source_at=timestamp(row["calculated_at"])
        recorded=read(side,{})
        if not recorded and scheduled and source_at<=at and 540<=(cut-at).total_seconds()<660:
            choice=third2_tickets(row,order)
            at=datetime.now(JST)
            if source_at<=at and 540<=(cut-at).total_seconds()<660:
                put(side,dict(key=key,cutoff=cut.isoformat(),calculated_at=at.isoformat(),
                    source_sha256=sha(path),source_calculated_at=row["calculated_at"],
                    policy=_THIRD_POLICY,training_n=222,training_through="2026-12-10",
                    training_blob=_THIRD_TRAINING_BLOB,odds_used=False,virtual_only=True,
                    production_eligible=False,**choice),immutable=True)
                recorded=read(side,{})
        if recorded:
            saved_at=timestamp(recorded["calculated_at"])
            if (recorded["key"]!=key or timestamp(recorded["cutoff"])!=cut
                or recorded["source_sha256"]!=sha(path) or recorded["policy"]!=_THIRD_POLICY
                or recorded["training_blob"]!=_THIRD_TRAINING_BLOB
                or not source_at<=saved_at<cut or not 540<=(cut-saved_at).total_seconds()<660
                or not recorded["virtual_only"] or len(set(recorded["tickets"]))!=2):
                raise ValueError("third2 sidecar provenance mismatch")
            summary["production_third2"]=recorded
            summary.pop("production_third2_status",None)
        else:
            summary["production_third2_status"]="pending" if scheduled and (cut-at).total_seconds()>=540 else "decision window missed"
    except (KeyError,ValueError,TypeError,AssertionError,OSError) as exc:
        summary["production_third2_status"]=f"{type(exc).__name__}: {exc}"


# Forward-only research comparison. The selection rule is frozen before
# outcomes; existing production tickets and third2 snapshots are untouched.
_MIX_FORWARD_POLICY = "axis-mixed-forward-v1"
def mixed_forward_choices(row, order):
    from scripts.x20_settlement import replay_choices, REPLAY_ORD
    if not np.array_equal(np.asarray(order)+1,np.asarray(REPLAY_ORD)):
        raise ValueError("mixed forward order mismatch")
    choices=replay_choices(row)
    def tickets(name):
        return ["".join(map(str,REPLAY_ORD[i])) for i in choices[name]]
    a,b,e,f=[tickets(k) for k in ("A_fixed_1","A_fixed_2","E_unrestricted_1","E_unrestricted_2")]
    m=f if a==e else a+e
    if len(set(m))!=2:raise ValueError("mixed forward duplicate")
    return dict(fixed1=a,fixed2=b,free2=f,mixed2=m,
        variable_second_disagree=m if set(b)!=set(f) else a)

def mixed_forward_snapshot(summary,row,order,path,dest,key,rev,cut,scheduled):
    if row.get("status")!="saved":return
    side=dest/"mixed_forward_predictions"/key/rev/"mixed.json"
    try:
        if row.get("key")!=key or timestamp(row["cutoff"])!=cut or row.get("virtual_only") is not True:
            raise ValueError("mixed forward source mismatch")
        source_at=timestamp(row["calculated_at"])
        at=datetime.now(JST)
        recorded=read(side,{})
        if not recorded and scheduled and source_at<=at and 540<=(cut-at).total_seconds()<660:
            choices=mixed_forward_choices(row,order)
            at=datetime.now(JST)
            if source_at<=at and 540<=(cut-at).total_seconds()<660:
                put(side,dict(key=key,cutoff=cut.isoformat(),calculated_at=at.isoformat(),
                    source_sha256=sha(path),source_calculated_at=row["calculated_at"],
                    policy=_MIX_FORWARD_POLICY,retrospective=False,virtual_only=True,
                    production_eligible=False,odds_used=False,methods=choices),immutable=True)
                recorded=read(side,{})
        if recorded:
            saved_at=timestamp(recorded["calculated_at"])
            if (recorded["key"]!=key or timestamp(recorded["cutoff"])!=cut
                or recorded["source_sha256"]!=sha(path) or recorded["policy"]!=_MIX_FORWARD_POLICY
                or not source_at<=saved_at<cut or not 540<=(cut-saved_at).total_seconds()<660
                or recorded.get("virtual_only") is not True or recorded.get("production_eligible") is not False
                or recorded["methods"]!=mixed_forward_choices(row,order)):
                raise ValueError("mixed forward provenance mismatch")
            summary["research_mixed_forward"]=recorded
            summary.pop("research_mixed_forward_status",None)
            # Operational display only; the validated forward snapshot is
            # the source of truth. No change to the adaptive purchase gate.
            chosen=recorded["methods"]["variable_second_disagree"]
            summary["production_variable2"]=dict(
                policy=recorded["policy"],method="variable_second_disagree",
                key=key,cutoff=recorded["cutoff"],calculated_at=recorded["calculated_at"],
                source_sha256=recorded["source_sha256"],snapshot_sha256=sha(side),
                tickets=chosen,points=len(chosen),
                fixed1=recorded["methods"]["fixed1"],fixed2=recorded["methods"]["fixed2"],
                free2=recorded["methods"]["free2"],mixed2=recorded["methods"]["mixed2"],
                virtual_only=True,production_eligible=False,display_enabled=True,
                retrospective=False,odds_used=False)
        else:
            summary["research_mixed_forward_status"]="pending" if scheduled and (cut-at).total_seconds()>=540 else "decision window missed"
    except (KeyError,ValueError,TypeError,AssertionError,OSError) as exc:
        summary["research_mixed_forward_status"]=f"{type(exc).__name__}: {exc}"


# Forward research only: fixed baseline X20 within-band probability ranking.
# Does not activate a purchase gate or replace existing production forecasts.
_HIGH_POLICY="high-payout-band-base-forward-v1"
_HIGH_BANDS={"20_50":(20,50),"50_100":(50,100),"100_plus":(100,None)}

def high_band_choices(row,order,quotes):
    q=np.asarray(row["probabilities"],float)
    if q.shape!=(120,) or not np.isfinite(q).all() or (q<0).any() or abs(q.sum()-1)>1e-6:
        raise ValueError("high research invalid probabilities")
    if not np.array_equal(np.asarray(order)+1,np.asarray(_THIRD_ORDERS)):
        raise ValueError("high research order mismatch")
    if "".join(map(str,_THIRD_ORDERS[int(q.argmax())]))!=row["trifecta"].replace("-",""):
        raise ValueError("high research forecast mismatch")
    if len(quotes)!=120 or any(not np.isfinite(o) or o<=0 for o in quotes):
        raise ValueError("high research incomplete market")
    out={}
    for name,(lo,hi) in _HIGH_BANDS.items():
        pool=[i for i,o in enumerate(quotes) if o>=lo and (hi is None or o<hi)]
        if len(pool)<2:
            out[name]={"status":"insufficient_band_quotes","candidate_count":len(pool)}
            continue
        ids=sorted(pool,key=lambda i:(-q[i],i))[:2]
        out[name]={"status":"saved","candidate_count":len(pool),"points":2,
            "tickets":[{"combination":"".join(map(str,_THIRD_ORDERS[i])),
                "odds":float(quotes[i]),"model_probability":float(q[i])} for i in ids]}
    return out

def high_market_snapshot(root,key,rev,cut,at):
    """Read one complete pre-cutoff 3T book from timed or reacquisition storage.

    The live collector now keeps the latest complete book under
    current_odds_reference/<key>/odds3t.json.  Keep the old timed snapshots as
    the preferred source, but accept the newer reference only after validating
    the URL identity, 120 combinations, publisher/fetch ordering, and the
    immutable cutoff supplied by the forecast.  The page's embedded deadline is
    not authoritative for a reacquisition record.
    """
    from urllib.parse import urlsplit,parse_qs
    venue,race=key.split("-")
    valid=[]
    candidates=[]
    for slot in (10,15,20):
        candidates.append((root/"timed"/key/f"{rev}-{slot:02}.json",slot,True))
    candidates.append((root/"current_odds_reference"/key/"odds3t.json",0,False))
    for p,slot,timed in candidates:
        try:
            obj=read(p,{})
            page=obj["pages"]["odds3t"] if timed else obj
            if page.get("status")!="saved" or page.get("matrix_complete") is not True:
                continue
            if timed:
                if timestamp(obj["deadline"])!=cut or timestamp(page["deadline"])!=cut:
                    continue
            source=page.get("source","")
            u=urlsplit(source);query=parse_qs(u.query)
            if u.hostname!="www.boatrace.jp" or not u.path.endswith("/odds3t"):
                continue
            if query.get("hd")!=[cut.strftime("%Y%m%d")] or query.get("jcd")!=[venue] or query.get("rno")!=[str(int(race))]:
                continue
            f=timestamp(page["fetched_at"]);pub=timestamp(page["publisher_at"])
            if not pub<=f<=at or pub.astimezone(JST).date()!=cut.date() or f>cut:
                continue
            odds=page.get("odds",{})
            quotes=[float(odds["-".join(map(str,o))]) for o in _THIRD_ORDERS]
            if not all(np.isfinite(v) and v>0 for v in quotes):
                continue
            valid.append((f,pub,slot,quotes,sha(p)))
        except (KeyError,ValueError,TypeError,OSError,AttributeError):
            continue
    if not valid:return None
    f,pub,slot,quotes,digest=max(valid,key=lambda x:x[:2])
    return dict(odds_at=f.isoformat(),publisher_at=pub.isoformat(),odds_slot=slot,
                market_sha256=digest,quotes=quotes)
def position_shadow(row,quotes):
    from scripts.x20_shadow_choices import position_shadow as select_shadow
    return select_shadow(row,quotes)


def high_forward_snapshot(summary,row,order,path,dest,root,key,rev,cut,scheduled):
    if row.get("status")!="saved":return
    side=dest/"high_forward_predictions"/key/rev/"high.json"
    try:
        if row.get("key")!=key or timestamp(row["cutoff"])!=cut or row.get("virtual_only") is not True:
            raise ValueError("high research source mismatch")
        source_at=timestamp(row["calculated_at"]);at=datetime.now(JST)
        recorded=read(side,{})
        if not recorded and scheduled and source_at<=at and 540<=(cut-at).total_seconds()<660:
            market=high_market_snapshot(root,key,rev,cut,at)
            if market:
                choices=high_band_choices(row,order,market["quotes"])
                extra={}
                if cut.date()>=date(2026,12,14):
                    try:extra['position_shadow']=position_shadow(row,market["quotes"])
                    except (ImportError,KeyError,ValueError,TypeError,ArithmeticError,IndexError):
                        extra['position_shadow_status']='invalid inputs or dependency'
                at=datetime.now(JST)
                if source_at<=at and 540<=(cut-at).total_seconds()<660:
                    put(side,dict(key=key,cutoff=cut.isoformat(),calculated_at=at.isoformat(),
                        policy=_HIGH_POLICY,source_sha256=sha(path),source_calculated_at=row["calculated_at"],
                        market=market,bands=choices,virtual_only=True,research_only=True,**extra,
                        production_eligible=False,retrospective=False),immutable=True)
                    recorded=read(side,{})
        if recorded:
            at=timestamp(recorded["calculated_at"]);market=recorded["market"]
            if (recorded["key"]!=key or timestamp(recorded["cutoff"])!=cut
                or recorded["policy"]!=_HIGH_POLICY or recorded["source_sha256"]!=sha(path)
                or timestamp(recorded["source_calculated_at"])!=source_at
                or not source_at<=at<cut or not 540<=(cut-at).total_seconds()<660
                or not timestamp(market["publisher_at"])<=timestamp(market["odds_at"])<=at
                or recorded.get("virtual_only") is not True or recorded.get("production_eligible") is not False
                or recorded.get("retrospective") is not False
                or recorded["bands"]!=high_band_choices(row,order,market["quotes"])):
                raise ValueError("high research sidecar provenance mismatch")
            summary["research_high_forward"]={k:v for k,v in recorded.items() if k!="market"}
            summary["research_high_forward"]["market"]={k:v for k,v in market.items() if k!="quotes"}
            summary.pop("research_high_forward_status",None)
        else:
            summary["research_high_forward_status"]="pending_or_market_missing" if scheduled and (cut-at).total_seconds()>=540 else "decision window missed"
    except (KeyError,ValueError,TypeError,AssertionError,OSError,AttributeError) as exc:
        summary["research_high_forward_status"]=f"{type(exc).__name__}: {exc}"


def tail_snapshot(summary,dest,root,scheduled):
    try:
        key=summary['key']
        cut=timestamp(summary['cutoff']).astimezone(JST)
        if str(cut.date())<'2026-12-14':return
        rev=cut.strftime('%H%M')
        side=dest/'tail_predictions'/key/rev/'two.json'
        rec=read(side,{})
        if not rec:
            now=datetime.now(JST)
            if not scheduled or not 540<=(cut-now).total_seconds()<660:return
            from scripts.tail_v1 import state,select,SHA
            b,e=entry(root,key,records(root,key,rev),now)
            if not b:
                summary['production_tail_status']='entry_missing'
                return
            boats={i:(x[0],'',*x[1:]) for i,x in b.items()}
            reason,tickets=select(state(),boats,*map(int,key.split('-')))
            market=high_market_snapshot(root,key,rev,cut,now) if tickets else None
            odds={}
            if market:
                odds={t:market['quotes'][_THIRD_ORDERS.index(tuple(map(int,t)))] for t in tickets}
                market={k:v for k,v in market.items() if k!='quotes'}
            at=datetime.now(JST)
            if not 540<=(cut-at).total_seconds()<660:return
            put(side,dict(key=key,policy='tail-split-v1',cutoff=cut.isoformat(),calculated_at=at.isoformat(),
                entry_fetched_at=e['fetched_at'],model_sha256=SHA,virtual_only=True,retrospective=False,
                status='saved' if tickets else 'skip',reason=reason,tickets=tickets,odds=odds,market=market),immutable=True)
            rec=read(side,{})
        at=timestamp(rec['calculated_at'])
        if (rec['key']==key and timestamp(rec['cutoff'])==cut and rec['policy']=='tail-split-v1'
            and rec['model_sha256']=='efe8a429d4b93bdee07eb948e3b4004abf65c5622cdf44bdb202358b4fbb9b25' and rec['virtual_only'] is True and rec['retrospective'] is False
            and timestamp(rec['entry_fetched_at'])<=at<=datetime.now(JST) and 540<=(cut-at).total_seconds()<660):
            summary['production_tail']=rec
    except Exception as exc:
        summary['production_tail_status']=f'{type(exc).__name__}: {exc}'

def x20_exacta_snapshot(summary,row,order,path,dest,key,rev,cut,scheduled):
    from model.exacta_reference import model_pair_rank_all
    if row.get("status")!="saved":return
    side=dest/"exacta_x20_predictions"/key/rev/"exacta.json"
    try:
        at=datetime.now(JST);source_at=timestamp(row["calculated_at"])
        source_odds=row.get("odds_used")
        if row.get("key")!=key or timestamp(row["cutoff"])!=cut or row.get("virtual_only") is not True or not isinstance(source_odds,bool) or not source_at<cut or source_at>at:
            raise ValueError("X20 exacta source mismatch")
        saved=read(side,{})
        # The pair marginal does not require a separate odds book. Preserve
        # whether the upstream model used odds, and save as soon as feasible.
        if not saved and scheduled and source_at<=at<cut:
            ranked_all=model_pair_rank_all(row["probabilities"],order)
            at=datetime.now(JST)
            if source_at<=at<cut:
                put(side,dict(policy="exacta-x20-marginal-v1",key=key,cutoff=cut.isoformat(),
                    calculated_at=at.isoformat(),source_calculated_at=row["calculated_at"],source_sha256=sha(path),
                    ranked=ranked_all[:5],research_ranked_all=ranked_all,virtual_only=True,retrospective=False,
                    production_eligible=False,odds_used=source_odds,source_odds_used=source_odds,
                    timing_policy="first-available-precutoff-v1"),immutable=True)
                saved=read(side,{})
        if saved:
            saved_at=timestamp(saved["calculated_at"])
            new_timing=saved.get("timing_policy")=="first-available-precutoff-v1"
            if saved.get("policy")!="exacta-x20-marginal-v1" or saved.get("key")!=key or timestamp(saved["cutoff"])!=cut or saved.get("source_sha256")!=sha(path) or not source_at<=saved_at<cut or saved_at>datetime.now(JST) or (not new_timing and not 540<=(cut-saved_at).total_seconds()<=660) or saved.get("virtual_only") is not True or saved.get("retrospective") is not False or saved.get("odds_used") is not source_odds:
                raise ValueError("X20 exacta snapshot mismatch")
            summary["research_exacta_x20"]=saved
            summary.pop("research_exacta_x20_status",None)
        else:
            summary["research_exacta_x20_status"]="pending" if scheduled and at<cut else "no pre-cutoff snapshot"
    except (KeyError,ValueError,TypeError,AssertionError,OSError) as exc:
        summary["research_exacta_x20_status"]=f"{type(exc).__name__}: {exc}"

def run(a):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from x_frozen_feature_adapter import index_history,build,predict,ORDER
    state=read(a.state/'x-frozen-research-state.json',{})
    parity=read(a.history/'x-adapter-parity-report.json',{})
    hp=a.history/'x-history-180d.json.gz'
    assert state['schema']=='X-frozen-research-state-v1' and parity['schema']=='x-adapter-parity-v1'
    assert parity['history_sha256']==sha(hp) and parity['state_sha256']==sha(a.state/'x-frozen-research-state.json')
    assert parity['history_through']==state['history_through'] and parity['replay_n']>=100
    assert max(parity['max_abs_probability_difference'].values())<2e-6
    assert st('F.03')==-.03 and st('.13')==.13 and st('') is None
    today=datetime.now(JST).date();base=date.fromisoformat(state['history_through']);assert base<today
    backfill=bool(getattr(a,'backfill',False))
    root=a.live/str(today);dest=a.out/str(today);history=json.loads(gzip.decompress(hp.read_bytes()))
    cov=extend(history,base,today,a.live)
    incomplete=any(c['unknown_schedule'] or c['missing'] or c['nonstandard'] for c in cov.values())
    idx=index_history(history)
    sch=read(root/'schedule.json',{});rows=sch.get('races',{}) if sch.get('date')==str(today) else {}
    axis_counts=history_counts(a.live,today)
    latest=[]
    prior={x['key']:x for x in read(dest/'x20_latest.json',{}).get('races',[]) if 'key' in x}
    report=None
    try:
        indexes=adaptive_one.sources(root)
        report=adaptive_one.review(root,dest,rows,prior,indexes,datetime.now(JST),a.source_sha,put)
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        print(f"::warning::Adaptive review unavailable: {exc}")
    # Score-time sidecars have a narrow 11–9 minute window.
    # Visit imminent scheduled races before historical sidecars.
    priority_now=datetime.now(JST)
    def decision_priority(item):
        key,r=item
        try:
            cut=timestamp(f"{today}T{r['deadline_jst']}:00+09:00")
            left=(cut-priority_now).total_seconds()
            rank=0 if r.get('status')=='scheduled' and 540<=left<=780 else 1 if r.get('status')=='scheduled' and left>0 else 2
            return (rank,cut,key)
        except (KeyError,ValueError,TypeError):
            return (3,priority_now,key)
    for key,r in sorted(rows.items(),key=decision_priority):
        try:cut=timestamp(f"{today}T{r['deadline_jst']}:00+09:00");v,n=map(int,key.split('-'))
        except (ValueError,TypeError,KeyError):continue
        rev=cut.strftime('%H%M');path=dest/'x20_predictions'/key/rev/'X20_60d_venue_frozen.json'
        old=read(path,{});now=datetime.now(JST);past_backfill=backfill and now>=cut;reason='waiting for saved G and matching observations'
        axis_fallback=None
        axis_path=dest/'axis_predictions'/key/rev/'axis.json'
        # Save axes before the expensive X20 calculation.  G is sufficient for
        # fixed/exclusion axes and must not wait behind the full bridge.
        if (r.get('status')=='scheduled' and now<cut) or (backfill and cut<=now):
            try:
                gp=dest/'predictions'/key/rev/'G_independent_positions.json'
                gg=read(gp,{})
                if gg.get('status')=='saved' and gg.get('model')=='G_independent_positions' and gg.get('key')==key:
                    axis_fallback=axis_snapshot_from_g(gg,ORDER,axis_counts,key,today,cut,a.source_sha,allow_past=backfill)
                    if axis_fallback:
                        put(axis_path,axis_fallback,immutable=True)
            except (KeyError,ValueError,TypeError,AssertionError,OSError):
                axis_fallback=None
        if old:
            summary={k:x for k,x in old.items() if k!='probabilities'}
            # Backfill derived display fields in the latest index only, preserving original snapshots.
            if old.get('status')=='saved' and 'exclusion24' not in summary:
                try:summary['exclusion24']=exclusion_summary(old['probabilities'],ORDER)
                except (KeyError,ValueError,TypeError) as exc:summary['exclusion24_error']=str(exc)
            # Existing immutable eight-ticket forecasts remain historical only.
            # Preserve their prior index metadata without collecting any new basket.
            previous=prior.get(key,{})
            if previous.get("cutoff")==old.get("cutoff") and previous.get("calculated_at")==old.get("calculated_at"):
                for field in ("production_axis8","production_fixed_axis"):
                    if field in previous and field not in summary:
                        summary[field]=previous[field]
            if old.get("status")=="saved" and not summary.get("production_fixed_axis") and not summary.get("production_axis8") and r.get("status")=="scheduled" and now<cut:
                axis=fixed_axis_record(old,ORDER,axis_counts,key,today,cut)
                if axis:
                    summary["production_fixed_axis"]=axis
            high_forward_snapshot(summary,old,ORDER,path,dest,root,key,rev,cut,r.get("status")=="scheduled")
            x20_exacta_snapshot(summary,old,ORDER,path,dest,key,rev,cut,r.get("status")=="scheduled")
            mixed_forward_snapshot(summary,old,ORDER,path,dest,key,rev,cut,r.get("status")=="scheduled")
            third2_snapshot(summary,old,ORDER,path,dest,key,rev,cut,r.get("status")=="scheduled")
            if axis_fallback:
                summary.update({"production_fixed_axis":axis_fallback["production_fixed_axis"],"production_axis8":axis_fallback["production_axis8"],"exclusion":axis_fallback.get("exclusion"),"exclusion24":axis_fallback.get("exclusion24"),"axis_saved_independently":True})
            elif summary.get("production_fixed_axis") and not axis_path.exists():
                put(axis_path,dict(key=key,date=str(today),model="axis_from_x20",policy="axis-save-first-v1",status="saved",cutoff=cut.isoformat(),calculated_at=summary.get("calculated_at"),production_fixed_axis=summary["production_fixed_axis"],production_axis8=summary["production_fixed_axis"],exclusion=summary.get("exclusion"),exclusion24=summary.get("exclusion24")),immutable=True)
            latest.append(summary);continue
        if ((r.get('status')=='scheduled' and cut-timedelta(minutes=20)<=now<cut)
                or (past_backfill and r.get('status')!='cancelled')):
            try:
                gp=dest/'predictions'/key/rev/'G_independent_positions.json'
                gg=read(gp,{})
                if gg.get('status')!='saved' or gg.get('model')!='G_independent_positions' or gg.get('key')!=key or not gg.get('virtual_only') :raise ValueError('G not saved')
                gt=timestamp(gg['calculated_at']);et=timestamp(gg['entry_fetched_at'])
                xt_raw=gg.get('exhibition_fetched_at')
                xt=timestamp(xt_raw) if xt_raw else None
                if timestamp(gg['cutoff'])!=cut or (not et<=gt<cut<=now if past_backfill else not et<=gt<=now<cut):raise ValueError('G timestamp mismatch')
                rr=records(root,key,rev);b,e=entry(root,key,rr,et)
                ex=select_preview(rr,cut,xt) if xt is not None else None
                if not b or timestamp(e['fetched_at'])!=et or (xt is not None and (not ex or timestamp(ex['fetched_at'])!=xt)):
                    raise ValueError('exact G inputs unavailable')
                ev=None if ex is None else [(float(x['exhibition_time']),st(x.get('exhibition_st_raw'))) for x in sorted(ex['preview']['boats'],key=lambda x:int(x['boat']))]
                regs=[b[l][0] for l in range(1,7)]
                p,g_source_mode=order_prior(gg['probabilities'],ORDER)
                if gg.get('trifecta') and '-'.join(str(x+1) for x in ORDER[p.argmax()])!=gg['trifecta']:raise ValueError('G order mismatch')
                _,out=predict(p,build(regs,ev,idx,today.toordinal()),v,state)
                q=out['order_60d_venue'];at=gt if past_backfill else datetime.now(JST)
                if not at<cut:raise ValueError('cutoff elapsed')
                absent=q@(~(ORDER[:,:,None]==np.arange(6)).any(1)).astype(float)
                positions=[q@(ORDER[:,j,None]!=np.arange(6)).astype(float) for j in range(3)]
                def best(x):
                    k=int(x.argmax());return {'lane':k+1,'probability':float(x[k])}
                limited=incomplete or gg.get('history_status')!='verified_prior_day' or ev is None or any(x[1] is None for x in ev or ())
                row=dict(key=key,model='X20_60d_venue_frozen',policy='X20-fixed-snapshot-research-v1',status='saved',
                    virtual_only=True,odds_used=bool(gg.get('odds_used')),production_eligible=False,cutoff=cut.isoformat(),calculated_at=at.isoformat(),
                    entry_fetched_at=e['fetched_at'],exhibition_fetched_at=ex['fetched_at'] if ex else None,retrospective=past_backfill,g_calculated_at=gg['calculated_at'],
                    g_source_mode=g_source_mode,g_odds_used=bool(gg.get('odds_used')),
                    source_sha=a.source_sha,g_source_sha=gg.get('source_sha'),g_file_sha256=sha(gp),state_sha256=parity['state_sha256'],
                    history_base=str(base),history_status='coverage_limited_reference' if limited else 'verified_prior_day_reference',
                    history_coverage=cov,g_history_status=gg.get('history_status'),exhibition_st_missing=6 if ev is None else sum(x[1] is None for x in ev),
                    exclusion={'outside_top3':best(absent),'positions':[best(x) for x in positions]},exclusion24=exclusion_summary(q,ORDER),**summarize(q))
                first=optimized_i(row,axis_counts,key,cut)
                if first:row["optimized_i"]=first
                if report:adaptive_one.freeze(row,report,indexes,a.source_sha)
                axis=fixed_axis_record(row,ORDER,axis_counts,key,today,cut,allow_past=past_backfill)
                if not past_backfill and datetime.now(JST)>=cut:raise ValueError("cutoff elapsed before fixed axis save")
                if axis:row["production_fixed_axis"]=axis
                put(path,row,immutable=True)
                summary={k:x for k,x in row.items() if k!="probabilities"}
                high_forward_snapshot(summary,row,ORDER,path,dest,root,key,rev,cut,r.get("status")=="scheduled")
                x20_exacta_snapshot(summary,row,ORDER,path,dest,key,rev,cut,r.get("status")=="scheduled")
                mixed_forward_snapshot(summary,row,ORDER,path,dest,key,rev,cut,r.get("status")=="scheduled")
                third2_snapshot(summary,row,ORDER,path,dest,key,rev,cut,r.get("status")=="scheduled")
                latest.append(summary);continue
            except (KeyError,ValueError,TypeError,AssertionError,OSError) as exc:reason=f'{type(exc).__name__}: {exc}'
        # Retry the preflight only when it could not read G on the first pass.
        if not old and not axis_fallback and ((r.get('status')=='scheduled' and now<cut) or (backfill and r.get('status')=='result_posted')):
            try:
                gp=dest/'predictions'/key/rev/'G_independent_positions.json'
                gg=read(gp,{})
                if gg.get('status')=='saved' and gg.get('model')=='G_independent_positions' and gg.get('key')==key:
                    axis_fallback=axis_snapshot_from_g(gg,ORDER,axis_counts,key,today,cut,a.source_sha)
                    if axis_fallback:
                        put(axis_path,axis_fallback,immutable=True)
                        reason='X20 pending; fixed/exclusion axes saved from G'
            except (KeyError,ValueError,TypeError,AssertionError,OSError) as exc:
                reason=f'{reason}; axis fallback failed: {type(exc).__name__}'
        if now>=cut:
            gp=dest/'predictions'/key/rev/'G_independent_positions.json'
            if not gp.exists():reason='G forecast missing before cutoff'
            elif prior.get(key,{}).get('reason') not in (None,'waiting for saved G and matching observations'):reason=prior[key]['reason']
            else:reason='G saved but X20 snapshot missing before cutoff'
        pending=dict(key=key,cutoff=cut.isoformat(),status='pending' if now<cut else 'unavailable',reason=reason)
        if axis_fallback:
            pending.update({"production_fixed_axis":axis_fallback["production_fixed_axis"],"production_axis8":axis_fallback["production_axis8"],"exclusion":axis_fallback.get("exclusion"),"exclusion24":axis_fallback.get("exclusion24"),"axis_saved_independently":True})
        latest.append(pending)
    from collections import Counter
    for item in sorted(latest,key=lambda x:x['cutoff']):
        tail_snapshot(item,dest,root,rows[item['key']].get('status')=='scheduled')
    latest.sort(key=lambda x:x['key'])
    counts=Counter(r['status'] for r in latest)
    missing=Counter(r.get('reason','unknown') for r in latest if r['status']=='unavailable')
    put(dest/'x20_latest.json',dict(date=str(today),adaptive_review=report,research_only=True,production_eligible=False,history_coverage=cov,coverage=dict(counts),fixed_axis_coverage={'saved':sum(bool(x.get('production_fixed_axis') or x.get('production_axis8')) for x in latest),'prior_day_result_n':sum(axis_counts[0].values())},unavailable_reasons=dict(missing),races=latest))
    print(json.dumps({'date':str(today),'saved':sum(x['status']=='saved' for x in latest),'scheduled':len(rows),'fixed_axis_saved':sum(bool(x.get('production_fixed_axis') or x.get('production_axis8')) for x in latest),'prior_day_result_n':sum(axis_counts[0].values()),'history_coverage':cov},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','state','history','live','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--source-sha',required=True)
    p.add_argument('--backfill',action='store_true',help='fill missing same-day X20 snapshots from saved pre-cutoff G forecasts')
    run(p.parse_args())
