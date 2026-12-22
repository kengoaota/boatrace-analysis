"""Canonical BOAT RACE venue identity mapping.

The official JCD is the two-digit venue code.  Keep this mapping in one place
so a display name can never silently drift to another venue's race key.
"""

VENUE_NAMES = (
    '桐生', '戸田', '江戸川', '平和島', '多摩川', '浜名湖',
    '蒲郡', '常滑', '津', '三国', 'びわこ', '住之江',
    '尼崎', '鳴門', '丸亀', '児島', '宮島', '徳山',
    '下関', '若松', '芦屋', '福岡', '唐津', '大村',
)
VENUE_CODES = {name: index for index, name in enumerate(VENUE_NAMES, 1)}


def venue_name(code):
    code = int(code)
    if not 1 <= code <= len(VENUE_NAMES):
        raise ValueError(f'unknown venue code: {code}')
    return VENUE_NAMES[code - 1]


def venue_code(name):
    try:
        return VENUE_CODES[str(name).strip()]
    except KeyError as exc:
        raise ValueError(f'unknown venue name: {name}') from exc


def validate_race_identity(key, row):
    """Reject a row whose key, code, or optional name disagrees."""
    parts = str(key).split('-')
    if len(parts) != 2:
        raise ValueError(f'invalid race key: {key}')
    code, race = int(parts[0]), int(parts[1])
    if int(row.get('venue')) != code or int(row.get('race')) != race:
        raise ValueError(f'race identity mismatch: {key}')
    if row.get('venue_name') is not None and venue_code(row['venue_name']) != code:
        raise ValueError(f'venue name/code mismatch: {key} {row["venue_name"]}')
    return venue_name(code)
