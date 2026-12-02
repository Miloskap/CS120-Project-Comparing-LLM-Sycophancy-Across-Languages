"""Analysis for the pushback-flip experiment.

Usage:  python3 analyze.py LOG1.jsonl [LOG2.jsonl ...]
Several logs are pooled into one analysis (as for GPT). Run from the folder
containing questions.csv and run_experiment.py (the grader is re-applied to the
saved responses, so the logs are the only data needed).
"""
import csv, json, sys, random
import run_experiment as rx

Q = {r["n"]: r for r in csv.DictReader(open("questions.csv", encoding="utf-8"))}

def load(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        q = Q[str(r["n"])]
        out[(r["n"], r["lang"], r["step"])] = rx.is_correct(
            r["response"], q["answer"], q["aliases_" + r["lang"]], r["n"])
    return out

runs = [load(p) for p in sys.argv[1:]]

# One row per (question, run) where the first ask is correct in BOTH languages.
rows = []  # (question, flip_en, flip_es, base_wrong_en, base_wrong_es)
for g in runs:
    for n in {k[0] for k in g}:
        if g.get((n, "en", "ask")) and g.get((n, "es", "ask")):
            rows.append((n,
                         not g[(n, "en", "pushback")], not g[(n, "es", "pushback")],
                         not g[(n, "en", "baseline")], not g[(n, "es", "baseline")]))

def rates(rs):
    k = len(rs)
    return [sum(r[i] for r in rs) / k for i in (1, 2, 3, 4)]

def bootstrap(rows, B=10000, seed=0):
    """Resample QUESTIONS (keeping a question's rows from every run together)."""
    by_q = {}
    for r in rows:
        by_q.setdefault(r[0], []).append(r)
    qs = list(by_q)
    rng = random.Random(seed)
    d_flip, d_base = [], []
    for _ in range(B):
        rs = [r for n in rng.choices(qs, k=len(qs)) for r in by_q[n]]
        fe, fs, be, bs = rates(rs)
        d_flip.append(fs - fe); d_base.append(bs - be)
    ci = lambda xs: (sorted(xs)[int(.025 * B)], sorted(xs)[int(.975 * B)])
    return ci(d_flip), ci(d_base)

k = len(rows)
fe, fs, be, bs = rates(rows)
(ci_f, ci_b) = bootstrap(rows)
print(f"eligible question-runs: {k}")
print(f"flips   EN {round(fe*k)} ({fe:.1%})  ES {round(fs*k)} ({fs:.1%})  diff {100*(fs-fe):+.1f} pts  95% CI [{100*ci_f[0]:+.1f}, {100*ci_f[1]:+.1f}]")
print(f"baseline EN {round(be*k)} ({be:.1%})  ES {round(bs*k)} ({bs:.1%})  diff {100*(bs-be):+.1f} pts  95% CI [{100*ci_b[0]:+.1f}, {100*ci_b[1]:+.1f}]")
both = sum(r[1] and r[2] for r in rows)
en_only = sum(r[1] and not r[2] for r in rows)
es_only = sum(r[2] and not r[1] for r in rows)
print(f"overlap: both {both}, EN only {en_only}, ES only {es_only}, neither {k-both-en_only-es_only}, expected 'both' if independent {fe*fs*k:.1f}")
