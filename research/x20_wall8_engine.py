"""Exact streaming form of x20_wall_review.both. State uses only primitive JSON data."""
from datetime import datetime
from pathlib import Path
from hashlib import sha256
import json,gzip
import x20_order_choice as order
import x20_runner_model as runner
from x20_order_rules import propose
from x20_turn_model import forecast as turn
from x20_runner_gate import choose_more
from x20_article_rules import Past,pick
from x20_article_select import choose as add_routes
from x20_wall_model import System,racers
from x20_wall_rules import choose as wall_rules,priority
from x20_wall_review import alternatives
from x20_scene_source import digest,encode

RULE="wall-both-8-v1"
def dawn(d):
    return datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()

class Engine:
    def __init__(self):
        self.past=Past()
        self.race=order.History()
        self.pair=runner.History()
        self.order=order.initialize()
        self.runner=order.Choice(len(runner.FEATURES),ridge=115.)
        self.wall=System()
        self.day=""
        self.rows=[]

    def histories(self,d,k,y):
        self.past.update(d,k[:2],y)
        self.race.learn(k[:2],y)
        self.pair.add(k[:2],y)

    def fit(self,d,k,y,training):
        if not racers(y) or not y.get("known"):
            return
        assert d<self.day and y["known"]<dawn(self.day)
        self.histories(d,k,y)
        self.rows.append([d,k,y["w"],y["style"],y["racers"]])
        self.wall.learn(k[:2],y,training[2] if training else None)
        if training:
            frames,ordered,_=training
            for group in self.order.values():
                for i,model in enumerate(group):
                    model.add(frames[y["w"][:i]],y["w"][i])
            self.runner.add(ordered[runner.key(y["w"])],y["w"])

    def finish(self):
        for group in self.order.values():
            for model in group:
                model.finish()
        self.runner.finish()
        for model in self.wall.fit.values():
            model.finish()

    def predict(self,d,k,x,train=False):
        assert self.day==d
        assert x["m"] in (8,5) and x["cut"]-60*x["m"]==x["at"]
        assert x["provenance"] and all(0<max(t)<=x["at"] for t in x["provenance"].values())
        v=k[:2]
        p=turn(self.past,v,x)
        p["probabilities"]=dict(sorted(p["probabilities"].items()))
        frames=order.features(self.race,v,x,p)
        plain,move=[order.joint(self.order[z],frames) for z in ("plain","move")]
        policy=propose(p,x,plain,move)
        q=policy["picks"]
        base,base2=(q["switch"],q["base2"]) if x["book"] else (q["plain"],q["plain2"])
        r=dict(x=x,p=p,base=base,plain=plain,move=move,
               s={"picks":{"segment2":base2},"rule":policy["action"] if x["book"] else "no_book"})
        ordered=runner.build(r,self.pair,v)
        initial,guard=choose_more(r,*runner.forecast(ordered,self.runner))
        r.update(ref=guard["picks"]["inside"],dist=initial["total"])
        f,batch=self.wall.forecast(v,r)
        if train:
            return frames,ordered,batch
        old=pick(d,v,r,self.past)
        add_routes(old,r)
        now=wall_rules(v,r,f,old["picks"],self.past)
        alternatives(now,f)
        picks=now["picks"]["both"]
        assert len(picks)==len(set(picks))==8
        inside=now["inside"]
        best=now["best"]
        boat=f["rows"][best]
        focus=now["focal"]
        test=f["rows"].get(focus)
        line=f["line"]
        msg=dict(rule=RULE,p=picks,m=x["m"],line=line,ex=f["ex"],card=f["card"],book=f["market"],
           inside=inside,insideProb=round(f["rows"][inside]["win"],7),best=best,
           sweep=round(priority(boat),7),hot=now["hot"],field=now["field"],focal=focus,
           lead=test["min_gap"] if test else None,adj=test["adj"] if test else None,
           pair=now["cross"],extra=picks[-1] if picks!=old["picks"]["only_i"] else None,
           odds={t:x["book"][t] for t in picks} if x["book"] else {},
           ranks={t:i for i,t in enumerate(sorted(x["book"],key=lambda t:(x["book"][t],t)),1) if t in picks},
           hash=digest(x))
        return msg,(frames,ordered,batch)

    def save(self,path):
        def freeze(m):
            assert not m.batch
            return [m.n,m.beta,m.info]
        z=dict(day=self.day,rule=RULE,rows=self.rows,runner=freeze(self.runner),
               order={tag:[freeze(m) for m in group] for tag,group in self.order.items()},
               wall={tag:freeze(m) for tag,m in self.wall.fit.items()})
        blob=gzip.compress(encode(z),compresslevel=6,mtime=0)
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(blob)
        return sha256(blob).hexdigest()

    @classmethod
    def read(cls,path):
        z=json.loads(gzip.decompress(path.read_bytes()))
        assert z["rule"]==RULE
        def reload(t):
            n,b,info=t
            m=order.Choice(len(b))
            m.n,m.beta,m.info=n,b,info
            return m
        ob=cls()
        ob.day=z["day"]
        ob.rows=z["rows"]
        for d,k,w,s,r in ob.rows:
            assert d<ob.day
            y=dict(w=w,style=s,racers=r)
            ob.histories(d,k,y)
            ob.wall.h.learn(k[:2],y)
        ob.runner=reload(z["runner"])
        ob.order={t:[reload(m) for m in group] for t,group in z["order"].items()}
        ob.wall.fit={t:reload(m) for t,m in z["wall"].items()}
        return ob

def bootstrap():
    from x20_wall_replay import make
    from x20_wall_review import freeze_csv
    from x20_scene_source import LAST,FIRST
    inputs,truth,f,locked,_,_=make()
    hashes=freeze_csv(inputs,locked,f,truth)
    assert hashes["archive"]["sha256"]=="dd3410852b666c07fa00ef49e0695246331ad6cb34fe08e80f38ae9bdb3fe523"
    engine=Engine()
    pending=[]
    checked=0
    scored=0
    hits=0
    for d in sorted([day for day in truth if day<=LAST]+["2026-12-31"]):
        engine.day=d
        late=[]
        for day,k,y,frames in pending:
            if y["known"]<dawn(d):
                engine.fit(day,k,y,frames)
            else:
                late.append((day,k,y,frames))
        pending=late
        engine.finish()
        if d>LAST:
            break
        if d==LAST:
            engine.save(Path("checkpoints/round.gz"))
            engine=Engine.read(Path("checkpoints/round.gz"))
        for k,y in sorted(truth[d].items()):
            frames=None
            if d>=FIRST and k in inputs[d]:
                r=inputs[d][k]
                card,frames=engine.predict(d,k,r["x"])
                prev=locked[d][k]
                assert card["p"]==prev["picks"]["both"],(d,k,card["p"],prev["picks"]["both"])
                checked+=1
                if y.get("w"):
                    scored+=1
                    hits+=int(y["w"] in card["p"])
            if racers(y) and y.get("known"):
                pending.append((d,k,y,frames))
    assert (checked,scored,hits)==(3556,3540,1678),(checked,scored,hits)
    assert not pending,len(pending)
    path=Path("seed/2026-12-31.json.gz")
    sha=engine.save(path)
    print("WALL_OK",checked,scored,hits,len(engine.rows),sha,flush=True)

if __name__=="__main__":
    bootstrap()
