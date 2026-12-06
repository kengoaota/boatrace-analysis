"""Event-driven notification of the existing formal forecast; no betting or login."""
import json, math, os, re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

JST = timezone(timedelta(hours=9))
VENUES = "桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村".split()


def eligible(root, key, row, now):
    """Fail closed: only the immutable, official 8-minute record for the current cutoff."""
    try:
        if row.get("status") != "scheduled" or not re.fullmatch(r"\d{2}-\d{2}", key):
            return None
        venue, race = map(int, key.split("-"))
        if not (1 <= venue <= 24 and 1 <= race <= 12):
            return None
        cutoff = datetime.fromisoformat(f"{root.name}T{row['deadline_jst']}:00+09:00")
        if now.astimezone(JST).date().isoformat() != root.name or now >= cutoff:
            return None
        path = root / "prediction_timed" / key / f"formal-{cutoff:%H%M}.json"
        p = json.loads(path.read_text(encoding="utf-8"))
        d = p["display"]
        if p["quality"] != "formal" or p["source_slot"] != 8 or d["decision"] != "buy":
            return None
        if (p["venue"], p["race"], datetime.fromisoformat(p["cutoff"])) != (venue, race, cutoff):
            return None
        planned = cutoff - timedelta(minutes=8)
        odds_at = datetime.fromisoformat(p["source_odds"])
        calc = datetime.fromisoformat(p["calculated_at"])
        if not (planned <= odds_at <= planned + timedelta(seconds=55)
                and odds_at <= calc <= planned + timedelta(seconds=90)
                and calc <= now <= calc + timedelta(seconds=90)):
            return None
        combo = d["combination"]
        parts = combo.split("-")
        if len(parts) != 3 or len(set(parts)) != 3 or any(x not in "123456" or len(x) != 1 for x in parts):
            return None
        odds, er = float(d["observed_odds"]), float(d["expected_return"])
        if not (math.isfinite(odds) and odds > 0 and math.isfinite(er) and er > 0):
            return None
        return {"event_id": f"{root.name}/{key}", "venue": VENUES[venue-1], "race": race,
                "cutoff": cutoff.isoformat(), "calculated_at": calc.isoformat(),
                "odds_at": odds_at.isoformat(), "model": p["model"], "combination": combo,
                "odds": odds, "expected_return": er}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def send_ntfy(url, token, event):
    # URL/token are GitHub Secrets. Never print them or include them in the journal.
    u = urlsplit(url)
    if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError("invalid HTTPS push URL")
    cutoff = datetime.fromisoformat(event["cutoff"])
    body = (f"{event['venue']}{event['race']}R 締切 {cutoff:%H:%M}\n"
            f"3連複 {event['combination']} / 8分前 {event['odds']:.1f}倍\n"
            f"モデル {event['model']} / 推定回収率 {event['expected_return']*100:.1f}%\n"
            "予測値であり利益は保証されません。投票は実行していません。")
    headers = {"Content-Type": "text/plain; charset=utf-8", "Title": "BOAT RACE forecast",
               "Tags": "chart_with_upwards_trend", "Priority": "default",
               # Android opens the official landing page only when the user taps.
               "Click": "https://spweb.brtb.jp/"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = Request(url, data=body.encode("utf-8"), headers=headers, method="POST")
    with urlopen(req, timeout=5) as res:
        if not 200 <= res.status < 300:
            raise RuntimeError("push rejected")


class Notifier:
    def __init__(self, root, sender=send_ntfy, clock=None):
        self.root = Path(root)
        self.sender = sender
        self.clock = clock or (lambda: datetime.now(JST))
        self.url = os.environ.get("BOATRACE_PUSH_URL", "").strip()
        self.token = os.environ.get("BOATRACE_PUSH_TOKEN", "").strip()
        self.seen = set()
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="race-notify")

    def consider(self, key, row):
        try:
            event = eligible(self.root, key, row, self.clock())
            if not event or key in self.seen:
                return
            folder = self.root / "notification_events"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (key + ".json")
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if old.get("status") != "not_configured" or not self.url:
                    self.seen.add(key)
                    return
            self.seen.add(key)
            self.pool.submit(self._dispatch, path, key, row.copy(), event)
        except Exception as exc:
            print("notification queue error:", type(exc).__name__, flush=True)

    def _dispatch(self, path, key, row, event):
        try:
            if not eligible(self.root, key, row, self.clock()):
                return
            if not self.url:
                atomic_json(path, dict(event, status="not_configured"))
                return
            # Record before network IO. Do not retry an ambiguous delivery.
            atomic_json(path, dict(event, status="attempted"))
            try:
                self.sender(self.url, self.token, event)
                state = "accepted_by_push_service"
            except Exception as exc:
                print("notification send error:", type(exc).__name__, flush=True)
                state = "delivery_unconfirmed_no_retry"
            atomic_json(path, dict(event, status=state))
        except Exception as exc:
            print("notification journal error:", type(exc).__name__, flush=True)

    def close(self):
        self.pool.shutdown(wait=True)
