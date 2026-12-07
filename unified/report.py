"""Publish a small pointer only after the checksummed release is published."""
import json
import os
from pathlib import Path


def load(folder,name):
    return json.loads((folder/name).read_bytes())


def receipt(folder):
    manifest=load(folder,"manifest.json")
    cohort=load(folder,"common-cohort.json")
    summary=load(folder,"summary.json")
    native=load(folder,"native.json")
    return dict(commit=manifest["code_commit"],run_id=manifest["run_id"],
                release=f"unified-db-{manifest['run_id']}-{os.environ['GITHUB_RUN_ATTEMPT']}",
                parent_release=manifest["restored_release"],branches=len(manifest["refs"]),
                ordered_reference=summary["ordered_reference"],counts=manifest["counts"],native=native,common_races=cohort["matched_races"],
                annual_range=[summary["first"],summary["last"]],learning=summary["learning"],
                stake_and_return={m:[x["bets"],x["stake"],x["return"],x["roi_percent"]]
                                  for m,x in cohort["scores"].items()},
                review=summary["research_questions"],handoff=load(folder,"handoff.json"))


if __name__=="__main__":
    print(json.dumps(receipt(Path("unified-output")),ensure_ascii=False,separators=(",",":")))
