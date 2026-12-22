from venue_identity import VENUE_NAMES, venue_code, venue_name, validate_race_identity

assert len(VENUE_NAMES) == 24
assert venue_code('浜名湖') == 6
assert venue_code('蒲郡') == 7
assert venue_code('常滑') == 8
assert venue_code('津') == 9
assert venue_name(8) == '常滑'
assert validate_race_identity('08-01', {'venue': 8, 'race': 1, 'venue_name': '常滑'}) == '常滑'
try:
    validate_race_identity('06-01', {'venue': 6, 'race': 1, 'venue_name': '常滑'})
except ValueError:
    pass
else:
    raise AssertionError('venue name/code mismatch was accepted')
print('venue identity contract PASS')
