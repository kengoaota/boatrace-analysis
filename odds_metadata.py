"""Parse only explicitly labeled official odds publication time; never infer it."""
import re
import unicodedata

_LABEL=re.compile(r'オッズ更新時間\s*[:：]?\s*([0-9]{1,2})\s*:\s*([0-9]{2})(?![0-9])')
_CLOCK=re.compile(r'(?<![0-9])([0-9]{1,2})\s*:\s*([0-9]{2})(?![0-9])')

def normalize(text):
    return unicodedata.normalize('NFKC',text)

def _times(matches):
    return {f'{int(m[0]):02}:{int(m[1]):02}' for m in matches if 0<=int(m[0])<=23 and 0<=int(m[1])<=59}

def odds_metadata(doc):
    frame=doc.select_one('.contentsFrame1') or doc
    text=normalize(frame.get_text(' ',strip=True))
    final=any(normalize(n.get_text(' ',strip=True)).strip()=='締切時オッズ'
              for n in frame.select('.tab4_time'))
    if not final:
        final=any(normalize(s).strip()=='締切時オッズ' for s in frame.stripped_strings)
    labeled=_times(_LABEL.findall(text))
    explicit=set()
    for node in frame.select('.tab4_refreshText'):
        explicit.update(_times(_CLOCK.findall(normalize(node.get_text(' ',strip=True)))))
    times=labeled|explicit
    return final,next(iter(times)) if len(times)==1 else None
