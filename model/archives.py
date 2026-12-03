"""Extract and verify official BOAT RACE program/results archives."""
from collections import Counter
import ctypes as C
from ctypes.util import find_library
import re

LIB_NAME = find_library('archive')
if not LIB_NAME:
    raise RuntimeError('libarchive is required (e.g. apt install libarchive13).')
LIB = C.CDLL(LIB_NAME)

def binding(name, restype, *args):
    func = getattr(LIB, name)
    func.restype = restype
    func.argtypes = args
    return func

ptr = C.c_void_p
new = binding('archive_read_new', ptr)
support = binding('archive_read_support_format_lha', C.c_int, ptr)
opening = binding('archive_read_open_filename', C.c_int, ptr, C.c_char_p, C.c_size_t)
header = binding('archive_read_next_header', C.c_int, ptr, C.POINTER(ptr))
contents = binding('archive_read_data', C.c_ssize_t, ptr, ptr, C.c_size_t)
free = binding('archive_read_free', C.c_int, ptr)

def text(path):
    archive = new()
    entry = ptr()
    try:
        if support(archive) < 0 or opening(archive, str(path).encode(), 16384) < 0 or header(archive, C.byref(entry)) < 0:
            raise ValueError(f'Cannot unpack {path}')
        parts = []
        buf = C.create_string_buffer(65536)
        while (count := contents(archive, buf, len(buf))) > 0:
            parts.append(buf.raw[:count])
        if count < 0:
            raise ValueError(f'Corrupt archive {path}')
        return b''.join(parts).decode('cp932', errors='replace')
    finally:
        free(archive)

MARKETS = ('単勝','複勝','２連単','２連複','３連単','３連複','拡連複')
VENUES = '桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村'.split()
DIGITS = str.maketrans('０１２３４５６７８９Ｒ：','0123456789R:')
NUMBER = r'(\d{1,3}\.\d{2})'
PROGRAM_LINE = re.compile(r'^([1-6])\s+(\d{4})(.*?)\d{2}.{2}\s*\d{2}([AB][12])\s*'
                          + r'\s*'.join([NUMBER]*4+[r'(\d{1,3})',NUMBER,r'(\d{1,3})',NUMBER])+r'(.*)$')
STARTER = re.compile(r'^\s{1,4}(\S{2})\s+([1-6])\s+(\d{4})\s+')
FINISH = re.compile(r'\s+\d{1,3}\s+\d{1,3}\s+(?:[\d.]+|-)\s+([0-6])\s+([FL]?\s*[\d.]+)')
PAY = re.compile(r'^\s+('+'|'.join(MARKETS)+r')\s+(.*)')
PAY_WIDE = re.compile(r'^\s{16,}([1-6]-[1-6]\s+\d+\s+人気.*)')
MONEY = re.compile(r'([1-6](?:-[1-6]){0,2})\s+(\d+)')
METHOD = re.compile(r'(逃げ|差し|まくり差し|まくり|捲り差し|捲り|抜き|恵まれ)\s*$')

B_VENUE = re.compile(r'^(\d{2})BBGN')
B_RACE = re.compile(r'^(\d{1,2})R\b')
B_TIME = re.compile(r'\d\d:\d\d')
K_VENUE = re.compile(r'^(\d{2})KBGN')
K_RACE = re.compile(r'^\s{1,4}(\d{1,2})R\s+.+H\s*\d+')

def program(source):
    venue = race = None
    out = {}
    for raw in source.splitlines():
        if loc := B_VENUE.match(raw):
            venue, race = int(loc[1]), None
            continue
        line = raw.translate(DIGITS).strip()
        if number := B_RACE.match(line):
            race = int(number[1])
            if venue and B_TIME.search(line):
                out[venue,race] = {}
            else:
                race = None
            continue
        if (venue,race) in out and (match := PROGRAM_LINE.match(line)):
            lane, registration, name, grade, *numbers, form = match.groups()
            vals = list(map(float, numbers))
            out[venue,race][int(lane)] = (int(registration), name.strip(), grade, vals[0], vals[2], vals[5], vals[7])
    return out

def results(source):
    venue = race = None
    out = {}
    for line in source.splitlines():
        if loc := K_VENUE.match(line):
            venue, race = int(loc[1]), None
            continue
        if number := K_RACE.match(line):
            race = int(number[1])
            if venue:
                out[venue,race] = ({}, {}, '')
            continue
        if (venue,race) not in out:
            continue
        lanes, pay, method = out[venue,race]
        if '登番' in line and (decision := METHOD.search(line)):
            out[venue,race] = (lanes,pay,decision[1])
        if start := STARTER.match(line):
            finish, lane, registration = start.groups()
            course, st = 0, None
            if result := FINISH.search(line, start.end()):
                course = int(result[1])
                try:
                    st = float(result[2])
                except ValueError:
                    pass
            lanes[int(lane)] = (int(registration), int(finish) if finish.isdecimal() else finish, course, st)
        wide = PAY_WIDE.match(line)
        entry = PAY.match(line)
        if entry or wide:
            name, value = entry.groups() if entry else ('拡連複', wide[1])
            if name not in ('単勝','複勝'):
                value = value.split('人気')[0]
            hits = {tuple(map(int, key.split('-'))):int(yen) for key,yen in MONEY.findall(value)}
            if hits:
                pay.setdefault(name,{}).update(hits)
    return out

def validate(boats, lanes, pay):
    if set(boats)!=set(range(1,7)):
        return '番組表6艇未照合'
    if set(lanes)!=set(boats) or any(lanes[i][0]!=boats[i][0] for i in boats):
        return '結果の艇・選手未照合'
    positions = {x[1]:i for i,x in lanes.items() if isinstance(x[1],int)}
    if set(positions)!=set(range(1,7)):
        return '6艇の通常着順なし'
    a,b,c = (positions[i] for i in (1,2,3))
    ordered = lambda *x: tuple(sorted(x))
    expected = [{(a,)},{(a,),(b,)},{(a,b)},{ordered(a,b)},{(a,b,c)},{ordered(a,b,c)},
                {ordered(a,b),ordered(a,c),ordered(b,c)}]
    if any(set(pay.get(k,{}))!=e or min(pay[k].values())<70 for k,e in zip(MARKETS,expected)):
        return '7券種の通常払戻未照合'
    return '分析対象'
