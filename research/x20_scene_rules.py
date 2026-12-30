"""Research only. predict() receives an as-of observation and prior-day summaries."""
from collections import Counter, defaultdict
from itertools import permutations

LANES = "123456"
ORDERS = ["".join(p) for p in permutations(LANES, 3)]
VENUES = "桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村".split()
# Qualitative priors only. No retrospective percentage enters the decision.
ATTACK = {"02", "04", "07", "11", "14", "22"}
INSIDE = {"07", "08", "09", "10", "12", "13", "24"}
WATER = {"03", "15", "16", "17", "18", "20"}


class History:
    def __init__(self):
        self.venue = defaultdict(Counter)
        self.player = defaultdict(Counter)
        self.recent = defaultdict(list)

    def learn(self, day, venue, y):
        if y.get("refund") or not y.get("racers") or not y.get("w"):
            return
        win = y["w"][0]
        for s, (pid, course, rank) in y["racers"].items():
            c = self.player[pid, course]
            c["n"] += 1
            c["rank"] += rank
            c["podium"] += s in y["w"]
            self.recent[pid, venue].append((day, rank))
            if s == win:
                c["win"] += 1
                c[y["style"]] += 1
                for key in (venue, "*"):
                    a = self.venue[key]
                    a["n"] += 1
                    a["inside"] += course == 1
                    a["center"] += course in (3, 4)
                    a["outside"] += course >= 5
                    a["sweep"] += y["style"] == "まくり"
                    a["pass"] += y["style"] == "差し"

    def features(self, day, v, card):
        nat, local = self.venue["*"], self.venue[v]
        def rate(key):
            national = nat[key]/nat["n"] if nat["n"] else 0
            return (local[key]+60*national)/(local["n"]+60), national
        inside, ni = rate("inside")
        center, nc = rate("center")
        racers = {}
        for s, (pid, *_) in card.items():
            c = self.player[pid, int(s)]
            recent = [r for d, r in self.recent[pid, v] if d < day][-5:]
            n = c["n"]
            racers[s] = dict(id=pid, n=n, rank=c["rank"]/n if n else None,
                             sweep=c["まくり"], passing=c["差し"], wins=c["win"],
                             recent=sum(recent)/len(recent) if len(recent) >= 2 else None)
        return dict(n=local["n"], inside=round(inside, 5), center=round(center, 5),
                    strong_in=(v in INSIDE or (local["n"] >= 36 and inside >= ni+.03)),
                    attack=(v in ATTACK or (local["n"] >= 36 and center >= nc+.03)),
                    water=v in WATER, racers=racers)


def xplus(x):
    if x not in ("2", "3", "4", "5"):
        raise ValueError("X must have an inside and outside neighbor")
    return [p for p in ORDERS if p[0] in ("1", x) and p[1] in ("1", x, str(int(x)+1))]


def blend(base, options, slots):
    """Keep the strongest lines. No extra stake when signals overlap."""
    keep = base[:-slots]
    choice = list(dict.fromkeys(keep + options + base))
    return choice[:len(base)]


def signal(card, ex, weather, profile, thin, *, require_weather=True):
    if not ex:
        return "no_ex", None
    if any(ex[i][1] != int(i) for i in LANES):
        return "moved", None
    if require_weather and not weather:
        return "no_weather", None
    if require_weather:
        wind, wave = weather
        if wind >= 5 or wave >= 5 or (profile["water"] and wave >= 4):
            return "rough_water", None
    if not card:
        return "no_card", None
    r = profile["racers"]
    times = {s:ex[s][0] for s in LANES}
    def rank(s):
        return 1+sum(t < times[s] for t in times.values())
    def faster(s, inner):
        return r[s]["n"] >= 2 and r[inner]["n"] >= 2 and r[s]["rank"]+.5 <= r[inner]["rank"]
    def strong(s):
        return card[s][4] >= 5.5 or (card[s][6] or 0) >= 35
    # Short archive substitutes are named explicitly. Never infer a six-month rate.
    for s in "2345":
        inner = str(int(s)-1)
        c = r[s]
        gap = times[inner]-times[s]
        if (gap >= 15 and rank(s) == 1 and c["recent"] is not None and c["recent"] <= 2.5
                and c["n"] >= 2 and c["sweep"] > c["passing"] and not card[s][2]):
            return "xplus_short", s
    for s in ("2", "4", "3", "5"):
        inner = str(int(s)-1)
        c = r[s]
        gap = times[inner]-times[s]
        if card[s][2] or not strong(s):
            continue
        if (s in "24" and c["n"] >= 2 and c["sweep"] > c["passing"] and rank(s) <= 2
                and gap >= 5 and (card[s][3] < card[inner][3] or faster(s, inner))):
            return ("sweep2" if s == "2" else "sweep45"), s
        if gap >= 10 and faster(s, inner):
            return "st_attack", s
    # Center attack proxy when course-specific histories are thin.
    if profile["attack"] and thin:
        for s in ("4", "3"):
            inner = str(int(s)-1)
            if (rank(s) <= 2 and times[inner]-times[s] >= 5 and card[s][2] == 0 and strong(s)
                    and card[s][3]+.01 <= card[inner][3]):
                return "center", s
    if (r["2"]["passing"] > r["2"]["sweep"] and r["2"]["n"] >= 2 and rank("2") <= 3
            and card["2"][4] >= card["1"][4] and card["2"][3] <= card["1"][3]):
        return "pass2", "2"
    if (card["1"][1].startswith("A") and all(card[i][1].startswith("B") for i in "23456")
            and sum(strong(i) and rank(i) <= 3 for i in "234") >= 2):
        return "class_gap", "1"
    if ex["6"][2] in ("-0.5", "-0.50") and rank("6") <= 3:
        return "tilt6", "6"
    if (profile["strong_in"] and not card["1"][2] and card["1"][4] >= 6 and rank("1") <= 3
            and card["1"][3] <= .17 and (card["1"][5] or 0) >= 5.5 and (card["1"][6] or 0) >= 30):
        return "inside", "1"
    return "neutral", None


def predict(day, v, obs, history, *, require_weather=True):
    prob = dict(zip(ORDERS, obs["prob"], strict=True))
    pair = Counter()
    for p, val in prob.items():
        pair[p[:2]] += val
    two = sorted(pair, key=lambda p:(-pair[p], p))
    three = sorted(prob, key=lambda p:(-prob[p], p))
    book = obs["book"]
    share = None
    if book:
        odds = sorted(book.values())
        share = sum(1/a for a in odds[:10])/sum(1/a for a in odds)
    card, ex = obs["entry"], obs["ex"]
    prof = history.features(day, v, card or {})
    rule, x = signal(card, ex, obs["weather"], prof, share is not None and share <= .35,
                     require_weather=require_weather)
    pool2, pool3 = [], []
    extra = {}
    if rule in ("xplus_short", "st_attack", "center"):
        pool3 = xplus(x)
        pool2 = sorted(set(p[:2] for p in pool3))
    elif rule == "sweep2":
        pool2 = ["2"+i for i in "3456"]
    elif rule == "sweep45":
        pool2 = ["45"]
        pool3 = [p for p in ORDERS if p[0] == "4" and "5" in p[1:]]
    elif rule == "pass2":
        pool2 = ["21"]
    elif rule == "tilt6":
        pool2 = ["16", "26"]
        pool3 = [p for p in ORDERS if p[0] in "12" and p[2] == "6"]
    elif rule == "class_gap":
        pool2 = ["14", "15", "16"]
        pool3 = [p for p in ORDERS if p[0] == "1" and p[2] in "456"]
    elif rule == "inside":
        pool2 = ["1"+i for i in "23456"]
    if not pool3:
        pool3 = [p for p in ORDERS if p[:2] in pool2]
    if rule in ("sweep2", "sweep45", "tilt6"):
        extra[rule] = pool2 if rule == "sweep2" else pool3
    # Separate exhibition-only X+1 benchmark, including cases lacking a player history.
    if ex and all(ex[i][1] == int(i) for i in LANES):
        best = min(ex[i][0] for i in LANES)
        axis = [i for i in "2345" if ex[i][0] == best and ex[str(int(i)-1)][0]-best >= 15]
        if len(axis) == 1:
            extra["xplus_time"] = xplus(axis[0])
    if rule in ("xplus_short", "st_attack", "center"):
        extra[rule] = pool3
    base2, base3 = two[:5], three[:8]
    alt2 = blend(base2, [p for p in two if p in pool2], 1)
    alt3 = blend(base3, [p for p in three if p in pool3], 2)
    # Keep the highest X20 probability tickets in each specified formation.
    plans = {"E":[base2, alt2], "T":[base3, alt3]}
    for name, bets in extra.items():
        plans[name] = [(two if len(bets[0]) == 2 else three)[:len(bets)], sorted(bets)]
    for a, b in plans.values():
        assert len(a) == len(set(a)) == len(b) == len(set(b))
    composite = 1/sum(1/book[p] for p in alt3) if book else None
    if require_weather:
        shadow = predict(day, v, obs, history, require_weather=False)
        for name, pair_plan in shadow["plans"].items():
            if name != "xplus_time":
                plans["dry_"+name] = pair_plan
    return dict(rule=rule, axis=x, minute=obs["m"], at=obs["at"], plans=plans, profile=prof,
                dry_rule=shadow["rule"] if require_weather else rule,
                dry_axis=shadow["axis"] if require_weather else x,
                share=share, synthetic=composite, weather=obs["weather"],
                six=(ex["6"][2] in ("-0.5", "-0.50") and sum(z[0] < ex["6"][0] for z in ex.values()) < 3)
                if ex and ex["6"][2] not in ("", "None", "-") else None)
