"""Network scheduling policy, independent of forecasts and outcomes."""
from datetime import timedelta

# Smallest useful groups first. The nine-minute snapshot is the protected
# publication input: it leaves a full minute for inference and propagation
# before the seven-minute display promise. The eight-minute pair is a later
# refresh, never a prerequisite for the first visible forecast.
MARKETS = ('odds3t', 'odds3f', 'odds2tf')


def critical(slot, page):
    return ((slot in (8, 9) and page in ('odds3t', 'odds3f', 'odds2tf', 'beforeinfo')) or
            (slot == 15 and page in MARKETS))


def timed_priority(item, attempts=None):
    _, planned, optional, ident, _, page, _ = item
    slot = ident[3]
    count = (attempts or {}).get(ident, 0)
    if critical(slot, page):
        # Give each race its first attempt before a stale quote is retried.
        # Keep the pair for one race adjacent during multi-venue collisions.
        # The 9-minute preview is mandatory. Place it after the ordered
        # books and before any remaining 15-minute pages. The 8-minute
        # update remains critical, but cannot displace the 9-minute first pass.
        if page == 'beforeinfo':
            return (int(count > 0), planned, 2 if slot == 9 else 3, slot, ident[1], 0)
        tier = 0 if slot == 9 else 1 if slot == 8 else 2 if page in ('odds3t', 'odds2tf') else 3
        rank = -1 if page == 'odds2tf' and slot in (9, 15) else MARKETS.index(page)
        return (int(count > 0), planned, tier, slot, ident[1], rank)
    return (3 + int(optional), planned, count, slot, ident[1], int(page not in MARKETS))


def protected_window(now, cutoffs):
    """Reserve the minute boundary for the first wave, even if another venue is busy."""
    for cutoff in cutoffs:
        delta = (cutoff - now).total_seconds()
        if any(-26 <= delta - slot * 60 <= 22 for slot in (9, 8, 15)):
            return True
    return False


def maintenance_allowed(now, started):
    """Night-only recovery, bounded even if an old job was delayed in Actions."""
    if not (now.hour == 23 or now.hour < 3):
        return False
    if now.hour == 2 and now.minute >= 50:
        return False
    return timedelta() <= now - started < timedelta(minutes=100)


def same_page_busy(tasks, key, page):
    # Two consumers of one page must not acquire it concurrently.
    for task in tasks:
        if len(task) < 2 or task[1] != key:
            continue
        kind = task[0]
        if kind in ('slot', 'delayed') and task[4] == page:
            return True
        if kind == 'reference' and task[2] == page:
            return True
        if (kind == 'entry' and page == 'racelist') or (kind == 'exhibition' and page == 'beforeinfo'):
            return True
    return False
