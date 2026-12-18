"""Publish committed producer deltas without rebasing a running collector."""
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime

MISSING = object()

def union(a, b):
    return list({json.dumps(x, sort_keys=True, ensure_ascii=False): x for x in (a or []) + (b or [])}.values())

def rank(page):
    return (page.get("status") == "saved", int(page.get("valid_quotes") or 0),
            page.get("exacta", {}).get("status") == "saved")

def timed(remote, local):
    if not remote:
        return local
    if (remote.get("deadline"), remote.get("slot")) != (local.get("deadline"), local.get("slot")):
        raise ValueError("timed snapshot identity mismatch")
    out = dict(remote)
    pages = dict(remote.get("pages") or {})
    for key, page in (local.get("pages") or {}).items():
        if key not in pages or rank(page) > rank(pages[key]):
            pages[key] = page
    out["pages"] = pages
    for key in ("required_pages", "optional_pages", "attempts"):
        out[key] = union(remote.get(key), local.get(key))
    required = out["required_pages"] or list(pages)
    out["required_pages"] = required
    out["page_status"] = {k: pages.get(k, {}).get("status","missing") for k in dict.fromkeys(required + list(pages))}
    out["status"] = ("complete" if required and all(out["page_status"][k] == "saved" for k in required)
                     else "partial" if pages else "missed")
    try:
        a,b = (datetime.fromisoformat(pages[k]["publisher_at"]) for k in ("odds3t","odds3f"))
        out["publisher_skew_seconds"] = abs((a-b).total_seconds())
    except (KeyError, ValueError, TypeError):
        pass
    return out

def merge(base, remote, local):
    # A changed producer key is applied; untouched keys from another lane survive.
    # Never propagate a deletion, including keys in historical race maps.
    if local is MISSING or local == base:
        return remote
    if remote is MISSING or remote == local:
        return local
    if isinstance(remote, dict) and isinstance(local, dict):
        base = base if isinstance(base, dict) else {}
        out = dict(remote)
        for k,v in local.items():
            out[k] = merge(base.get(k,MISSING), remote.get(k,MISSING), v)
        return out
    return local

def main(root, base, head):
    def git(*args, data=None, env=None, check=True):
        p = subprocess.run(["git","-C",root,*args], input=data, stdout=subprocess.PIPE,
                           env=env, check=check)
        return p.stdout
    git("fetch","--no-tags","--depth=1","origin",
        "+refs/heads/boatrace-live:refs/remotes/origin/boatrace-live")
    remote = git("rev-parse","origin/boatrace-live").decode().strip()
    paths = git("diff","--name-only","--diff-filter=AM","-z",base,head,"--","live/").decode().split("\0")
    def obj(ref,path):
        p = subprocess.run(["git","-C",root,"show",f"{ref}:{path}"], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL)
        return json.loads(p.stdout) if p.returncode == 0 else MISSING
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ,"GIT_INDEX_FILE":os.path.join(tmp,"index")}
        git("read-tree",remote,env=env)
        for path in paths:
            if not path.endswith(".json"):
                continue
            a,b,c = (obj(ref,path) for ref in (base,remote,head))
            if c is MISSING:
                continue
            if b is MISSING:
                out = c
            elif "/timed/" in path:
                out = timed(b,c)
            elif any(s in path for s in ("/delayed_odds/","/current_odds_reference/")) and isinstance(b,dict) and isinstance(c,dict) and "status" in b and "status" in c:
                out = b if rank(b) >= rank(c) else c
            elif "/results/" in path and isinstance(b,dict) and b.get("status") in ("confirmed","cancelled"):
                out = b
            else:
                out = merge(a,b,c)
            if out == b:
                continue
            content = (json.dumps(out,ensure_ascii=False,separators=(",",":"))+"\n").encode()
            blob = git("hash-object","-w","--stdin",data=content).decode().strip()
            git("update-index","--add","--cacheinfo",f"100644,{blob},{path}",env=env)
        tree = git("write-tree",env=env).decode().strip()
    if tree == git("rev-parse",remote+"^{tree}").decode().strip():
        return
    commit = git("-c","user.name=github-actions[bot]","-c","user.email=41898282+github-actions[bot]@users.noreply.github.com",
                 "commit-tree",tree,"-p",remote,"-m","Publish committed live observations without rebasing collector").decode().strip()
    # Non-fast-forward rejects the transaction; caller retries against the new tip.
    git("push","origin",commit+":refs/heads/boatrace-live")
    git("update-ref","refs/remotes/origin/boatrace-live",commit)

if __name__ == "__main__":
    main(*sys.argv[1:])

