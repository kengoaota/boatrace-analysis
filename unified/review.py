"""Generate research questions only when the frozen venue plans supply evidence."""
def review(plan):
    if not plan:
        return [{"reason":"missing_plan","question":"Check for a successful scheduled learning run."}]
    groups={}
    for venue,row in plan["venues"].items():
        metrics=row["active_metrics"]
        if not row["observed_races"]:
            reason="no_settled_observations"
        elif row["decision"] in ("rejected","insufficient_holdout"):
            reason=row["decision"]
        elif metrics["bets"]>=plan["minimum_bets"] and metrics["roi"]<=95:
            reason="return_at_or_below_95"
        else:
            continue
        groups.setdefault(reason,[]).append(int(venue))
    questions={"no_settled_observations":"Check pre-cutoff snapshots and confirmed B/K coverage.",
               "rejected":"Inspect holdout changes in hit rate and largest-payout sensitivity.",
               "insufficient_holdout":"Measure independent observations accrued since challenger freeze.",
               "return_at_or_below_95":"Review recent venue results before freezing a new challenger."}
    return [dict(reason=k,venues=sorted(v),question=questions[k]) for k,v in sorted(groups.items())]
