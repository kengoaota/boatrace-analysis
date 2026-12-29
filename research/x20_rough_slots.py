"""Three-ticket controls for the pre-existing 15x alert. No outcomes, times or balances here."""
from x20_rough_choice import market

# No model selection on the current race. Alternative rankings always preserve ticket count.
def design(book,pairs,third,core,base):
    profile=market(book)
    if not pairs or not third or not core or not base or profile is None or profile[3]<15:return {}
    pairset=set(pairs)
    def rank(t):return (t[1]+t[0] not in pairset,t[2] not in third,book[t],t)
    pool=sorted((t for t in book if book[t]>=30),key=rank)
    if len(pool)<5:return {}
    def fill(start,ordered=pool):
        return list(dict.fromkeys([*start,*ordered]))[:3]
    def spread(start,key):
        held=list(start)
        for _ in range(3-len(held)):
            covered=set(map(key,held))
            held.append(min((t for t in pool if t not in held),
                key=lambda t:(*rank(t)[:2],key(t) in covered,book[t],t)))
        return held
    def support(yes):
        return fill(base,sorted(pool,key=lambda t:(*rank(t)[:2],(t[:2] in pairset)!=yes,book[t],t)))
    def guard():
        # Keep every original K3 ticket. Reserve the extra only when quoted at 100x or higher.
        return fill(core+[t for t in base if t not in core and book[t]>=100])
    alt=sorted((t for t in book if book[t]>=20),key=rank)
    first=third[0]
    prefer1=sorted(pool,key=lambda t:(*rank(t)[:2],t[2]!=first,book[t],t))
    bypair=lambda t:t[:2]
    tail=lambda t:t[2]
    result=dict(cap3=fill(base),tri=pool[:3],
        pairSpread=spread(base,bypair),thirdSpread=spread(base,tail),winnerSpread=spread(base,lambda t:t[0]),
        triPairs=spread([],bypair),triThird=spread([],tail),
        bothWays=support(True),newWay=support(False),third1=fill(base,prefer1),
        floor20=fill(base,alt),core=fill(core),guard=guard(),
        first=fill(base[:1]),reserveOne=fill(base[:2]))
    assert all(len(v)==len(set(v))==3 and set(v)<=set(book) for v in result.values())
    return result

def cause(w,lines):
    if w in lines:return 'hit'
    if any(t[:2]==w[:2] for t in lines):return 'thirdOnly'
    if w[1]+w[0]+w[2] in lines:return 'swap12Only'
    if any(t[:2]==w[1]+w[0] for t in lines):return 'swap12AndThird'
    if any(set(w)==set(t) for t in lines):return 'otherPermutation'
    if any(w[2]==t[2] for t in lines):return 'sameThirdOtherPair'
    return 'otherPairAndThird'

def frontier(w,pairs,third,price):
    if price<30:return 'quotedUnder30'
    if w[1]+w[0] not in pairs:return 'notReversedPair'
    if w[2] not in third:return 'thirdOutsideTwo'
    return 'inPool'
