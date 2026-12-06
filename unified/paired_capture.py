"""Instrument only the reporting boundary of the unchanged native M3/M4 replay."""
import csv
import runpy
import sys
from pathlib import Path

# This file is copied into the isolated snapshot. Run its module as __main__ to
# preserve all CLI defaults, validation, JSON outputs and model calculations.
from model import quant_portfolio
from model.venue_research import KEYS

original_compare=quant_portfolio.compare


def capture(days,eval_start):
    with Path("quant-races.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        for day,rows in days:
            if day<eval_start:
                continue
            for venue,race,picks,quant,winner,payment in rows:
                writer.writerow((day,venue,race,KEYS[quant],KEYS[winner],round(100*payment)))
    return original_compare(days,eval_start)


if __name__=="__main__":
    quant_portfolio.compare=capture
    runpy.run_module("scripts.replay_quant_portfolio",run_name="__main__")
