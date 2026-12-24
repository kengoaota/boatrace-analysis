"""Regression tests for the independent exact-third model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.third_place_independent import predict


def main():
    boats = {
        1: (1001, "A1", 6.0, 5.5, 42.0, 38.0),
        2: (1002, "A2", 5.0, 4.8, 36.0, 35.0),
        3: (1003, "B1", 4.5, 4.0, 31.0, 33.0),
        4: (1004, "A2", 5.2, 5.0, 37.0, 36.0),
        5: (1005, "B1", 4.1, 3.8, 30.0, 31.0),
        6: (1006, "B2", 3.5, 3.2, 28.0, 29.0),
    }
    history = {
        (1, rider): [(boat, 3 if boat == 2 else 4, boat, .14 + boat / 100)
                     for _ in range(12)]
        for boat, (rider, *_rest) in boats.items()
    }
    preview = {"boats": [{"boat": boat, "exhibition_time": 6.70 + boat / 100}
                         for boat in range(1, 7)]}
    trifecta_odds = {
        f"{a}-{b}-{c}": 10.0 + a + b + c
        for a in range(1, 7) for b in range(1, 7) for c in range(1, 7)
        if len({a, b, c}) == 3
    }
    result = predict(boats, 1, history, preview, (3.0, 1.0, None), trifecta_odds)
    assert result["status"] == "ready"
    assert result["inputs"]["market_odds_used"] is True
    assert result["inputs"]["target_band_odds_used"] is True
    assert result["shadow_only"] is True
    assert result["inputs"]["five_way_used"] is False
    assert result["inputs"]["x20_used"] is False
    assert result["inputs"]["trifecta_model_used"] is False
    assert set(result["probabilities"]) == {str(n) for n in range(1, 7)}
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-5
    assert result["candidate"] in range(1, 7) or result["candidate"] is None


if __name__ == "__main__":
    main()

