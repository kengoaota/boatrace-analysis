"""Export one immutable, content-addressed day for the 06:00 Library task."""
import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED


def export_day(live, day, commit, output):
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('pin the exact boatrace-live commit')
    folder = live/day.isoformat()
    candidates = sorted(p for p in folder.rglob('*.json') if p.is_file())
    if not candidates:
        raise ValueError('no live data for date')
    files = []
    counts = {}
    for path in candidates:
        rel = path.relative_to(folder)
        if path.is_symlink() or folder not in path.resolve().parents:
            raise ValueError('unexpected archive entry')
        raw = path.read_bytes()
        value = json.loads(raw)
        if value.get('date', day.isoformat()) != day.isoformat():
            raise ValueError(f'wrong date in {rel}')
        if 'venue' in value and not 1 <= value['venue'] <= 24:
            raise ValueError(f'invalid venue in {rel}')
        if 'race' in value and not 1 <= value['race'] <= 12:
            raise ValueError(f'invalid race in {rel}')
        files.append((rel.as_posix(), raw, sha256(raw).hexdigest()))
        group = rel.parts[0] if len(rel.parts)>1 else 'root'
        counts[group] = counts.get(group, 0)+1
    digest = sha256(''.join(f'{name}\0{h}\n' for name,_,h in files).encode()).hexdigest()
    manifest = {'schema':1,'date':day.isoformat(),'source_branch':'boatrace-live','source_commit':commit,
                'digest':digest,'counts':counts,
                'timed_coverage': 'see manifest_timed.json' if (folder/'manifest_timed.json').is_file() else 'not measured in legacy collector',
                'files':{name:h for name,_,h in files}}
    target=output/f'boatrace_live_{day:%Y%m%d}_{digest[:12]}.zip'
    if not target.exists():
        with ZipFile(target,'x',compression=ZIP_DEFLATED) as archive:
            archive.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
            for name,raw,_ in files:
                archive.writestr(f'live/{day}/{name}',raw)
    with ZipFile(target) as archive:
        if archive.testzip() or json.loads(archive.read('manifest.json'))['digest']!=digest:
            raise ValueError('daily ZIP failed integrity check')
    return target,manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('live',type=lambda s:Path(s).resolve())
    parser.add_argument('day',type=date.fromisoformat)
    parser.add_argument('commit')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    target,manifest=export_day(args.live,args.day,args.commit,args.output)
    print(target)
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'},ensure_ascii=False))
