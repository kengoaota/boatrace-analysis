"""Skip identical completed or failed inputs across GitHub-hosted runners."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

BRANCH="unified-run-state"


def git(*args,cwd=None):
    return subprocess.check_output(["git",*args],cwd=cwd,text=True).strip()


def previous():
    found=git("ls-remote","origin","refs/heads/"+BRANCH)
    if not found:
        return None,None
    sha=found.split()[0]
    git("fetch","--depth=1","--no-tags","origin",sha)
    return sha,json.loads(git("show",sha+":last.json"))


def fingerprint():
    # Reports and execution markers are our outputs, excluded from the input identity.
    refs={}
    for row in git("ls-remote","--heads","origin").splitlines():
        sha,ref=row.split()
        name=ref.removeprefix("refs/heads/")
        if name not in (BRANCH,"unified-reports"):
            refs[name]=sha
    refs["_research_program"]=git("rev-parse","HEAD")
    return hashlib.sha256(json.dumps(refs,sort_keys=True).encode()).hexdigest()


def native_definition():
    # This replay uses immutable historical inputs, independent of current live updates.
    files=["unified/triple_worker.py","unified/triple.py",".github/workflows/unified-research.yml"]
    return hashlib.sha256(b"".join(Path(p).read_bytes() for p in files)).hexdigest()


def record(signature,outcome):
    if not re.fullmatch("[0-9a-f]{64}",signature) or outcome not in ("success","failure"):
        raise ValueError("Invalid attempt marker")
    base,_=previous()
    with tempfile.TemporaryDirectory() as temp:
        folder=str(Path(temp)/"state")
        if base:
            git("worktree","add","--detach",folder,base)
        else:
            git("worktree","add","--orphan","-b","marker-"+os.environ["GITHUB_RUN_ID"],folder)
        try:
            data={"signature":signature,"outcome":outcome,"run_id":os.environ["GITHUB_RUN_ID"]}
            report=Path("unified-output/native.json")
            if outcome=="failure" and report.is_file() and report.stat().st_size:
                result=json.loads(report.read_text()).get("M2/M3/M5",{})
                if result.get("mismatch_count"):
                    data["native_exception"]={"definition":native_definition(),"run_id":data["run_id"],
                                               "count":result["mismatch_count"],"examples":result["examples"]}
            (Path(folder)/"last.json").write_text(json.dumps(data)+"\n")
            git("add","last.json",cwd=folder)
            git("-c","user.name=github-actions","-c","user.email=github-actions@users.noreply.github.com",
                "commit","-m","Record research input status",cwd=folder)
            git("push","origin","HEAD:refs/heads/"+BRANCH,cwd=folder)
        finally:
            git("worktree","remove",folder)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["check","record"])
    p.add_argument("--signature")
    p.add_argument("--outcome")
    a=p.parse_args()
    if a.mode=="record":
        record(a.signature,a.outcome)
    else:
        signature=fingerprint()
        _,last=previous()
        skip=bool(last and last["signature"]==signature)
        if skip:
            print("Identical inputs; previous run",last["run_id"],last["outcome"])
        mismatch=last and last.get("native_exception")
        if mismatch and mismatch["definition"]==native_definition():
            skip=True
            print("Unresolved pinned replay exception",mismatch["run_id"])
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:
            print("signature="+signature,"changed="+str(not skip).lower(),sep="\n",file=f)
