#!/usr/bin/env python3
"""Every Table I policy replayed on the earlier all-tier response collection alone (MEDIC or EIDSeg).

    python3 revision/earlier_response_replay/earlier_response_replay.py [medic|eidseg]

Why: in the main evaluation each policy is scored on the "run answer set": the answers the live run returned for
the tiers it visited, and the earlier all-tier answers for the tiers it did not visit. All policies share that set,
but its make-up depends on the deployed policy's path. Here every policy is routed AND scored on the earlier
all-tier collection only (one answer per image and tier, collected before the live run, with GPT-4o scores of that
collection).

Kept exactly as in Table I: the deployed routers (joblib files), the Confidence-Only thresholds, the FrugalGPT-inspired
scorers and thresholds (refit with the same deterministic recipe and checked against learned_cascade.py), the
Primary-Only recipe (deterministic decision trees, cross-tier features kept), the per-image tier cost traces and the
auxiliary-cost estimates. The fixed-count permutation test is repeated with the termination counts that the deployed
routers produce on this set. No new inference or device runs.

Column "run set" recomputes Table I with the same functions, as a check that the replay code matches the paper.
"""
import contextlib
import io
import runpy
import sys
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binomtest

warnings.filterwarnings("ignore")  # sklearn version notice when unpickling; routes are checked against the run below
HERE = Path(__file__).resolve().parent
M5VLM = HERE.parents[1]
DATASET = sys.argv[1] if len(sys.argv) > 1 else "medic"
assert DATASET in ("medic", "eidseg")
sys.argv = [str(M5VLM / "analysis/main_results/learned_cascade.py"), DATASET]
with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path(sys.argv[0])
G = L["G"]
from common import safe_float, safe_int, stage1_features, stage2_features  # noqa: E402  (path set by results_table.py)

ids, run, alltier, cost, ours = L["ids"], L["run"], L["alltier"], L["cost"], list(L["ours"])
per_image, AUX, Scorer, pans, qp, LC, SCORES = L["per_image"], L["AUX"], L["Scorer"], L["pans"], L["qp"], L["LC"], L["SCORES"]
prof, pids, y = L["prof"], L["pids"], L["y"]
Q_RUN = G["Q"]["run"] if DATASET == "medic" else G["Q_RUN"]
Q_ALL = G["Q"]["all-tier"] if DATASET == "medic" else G["Q_ALL"]
REF = G["ref"]
C1, C2 = G["C1"], G["C2"]
ROUTERS = M5VLM / ("deployment/routers" if DATASET == "medic" else "revision/eidseg/runtime/policies")
TIERS, TAU, Q_TH, N = ("m5_a", "pi_a", "jetson"), 0.10, 0.65, len(ids)


# ---------------------------------------------------------------- the two answer sets
def run_rec(i):
    """answers the routers saw in the live run (Pi answers from the earlier collection where the run did not reach Pi)"""
    pi = run[i].get("pi") or {}
    return {**run[i]["m5"], "pi_a": pi.get("pi_a") or alltier[i]["pi_a"], "pi_b": pi.get("pi_b") or alltier[i]["pi_b"],
            "pi_a_conf_detail": run[i].get("pi_a_conf_detail") or alltier[i].get("pi_a_conf_detail") or {}}


SETS = {"run": ([run_rec(i) for i in ids], Q_RUN), "earlier": ([alltier[i] for i in ids], Q_ALL)}


# ---------------------------------------------------------------- policies
def deployed(recs):
    p1, p2 = (joblib.load(ROUTERS / f) for f in ("stage1_m5_router.joblib", "stage2_pi_router.joblib"))
    a = p1["model"].predict([[stage1_features(r)[k] for k in p1["feature_keys"]] for r in recs])
    b = p2["model"].predict([[stage2_features(r)[k] for k in p2["feature_keys"]] for r in recs])
    return ["m5_a" if u == 1 else ("pi_a" if v == 1 else "jetson") for u, v in zip(a, b)]


def conf_only(recs):
    return ["m5_a" if (r["m5_a"].get("conf") or 0) >= C1 else ("pi_a" if (r["pi_a"].get("conf") or 0) >= C2 else "jetson")
            for r in recs]


def po1(rec):
    a = rec["m5_a"]
    return {"m5a_cat": a.get("cat", ""), "m5a_sev": safe_int(a.get("sev")), "m5a_conf": safe_int(a.get("conf"))}


def po2(rec):
    out, pa = po1(rec), rec["pi_a"]
    sev = safe_int(pa.get("sev"))
    out.update(pia_cat=pa.get("cat", ""), pia_sev=sev, pia_conf=safe_int(pa.get("conf")),
               pia_min_logprob=safe_float((rec.get("pi_a_conf_detail") or {}).get("min_logprob"), -5.0),
               m5a_pia_cat_match=int(rec["m5_a"].get("cat") == pa.get("cat")),
               m5a_pia_sev_diff=abs(safe_int(rec["m5_a"].get("sev")) - sev))
    return out


make_dt, to_matrix = G["make_dt"], G["to_matrix"]
x1, k1, c1i, n1i = to_matrix([po1(prof[i]) for i in pids])
PO1 = make_dt(c1i, n1i, depth=4).fit(x1, (y == "m5_a").astype(int))
tr2 = [j for j in range(len(pids)) if y[j] != "m5_a"]
x2, k2, c2i, n2i = to_matrix([po2(prof[pids[j]]) for j in tr2])
PO2 = make_dt(c2i, n2i, depth=4).fit(x2, (y[tr2] == "pi_a").astype(int))


def primary_only(recs):
    a = PO1.predict([[po1(r)[k] for k in k1] for r in recs])
    b = PO2.predict([[po2(r)[k] for k in k2] for r in recs])
    return ["m5_a" if u else ("pi_a" if v else "jetson") for u, v in zip(a, b)]


FINAL = {t: Scorer(True).fit(pans[t], qp[t].astype(int)) for t in ("m5_a", "pi_a")}  # same recipe as learned_cascade.py
same = all(np.allclose(FINAL[t].score(L["held"][t]), SCORES[True][k]) for k, t in enumerate(("m5_a", "pi_a")))
PICKS = {"cost-matched": LC[True]["closest-cost"][0], "quality-constrained": LC[True].get("quality", (None,))[0]}


def frugal(recs, pick):
    g = PICKS[pick]
    s1, s2 = FINAL["m5_a"].score([r["m5_a"] for r in recs]), FINAL["pi_a"].score([r["pi_a"] for r in recs])
    return list(np.where(s1 >= g[2], "m5_a", np.where(s2 >= g[3], "pi_a", "jetson")))


def reference(qset):
    if qset == "earlier":  # the oracle labels of Table I's offline reference were built on this collection
        return [REF[i]["oracle_label"] for i in ids]
    out = []
    for i in ids:  # rebuilt on the run answer set, as results_table.py does for Table I
        best = max(Q_RUN[i].values())
        out.append(min((t for t in TIERS if best - Q_RUN[i][t] <= TAU + 1e-12), key=lambda t: cost[i][t]["energy_j"]))
    return out


def skip_pi_costs(tiers):  # M5--Jetson Cascade, as learned_cascade.py: Pi->Jetson hop and Jetson as the proxy
    out = []
    for i, t in zip(ids, tiers):
        m5, pi, jt = cost[i]["m5_a"], cost[i]["pi_a"], cost[i]["jetson"]
        lat, kib, j = m5["latency_ms"] / 1000, 0.0, m5["energy_j"] + AUX[0]
        if t == "jetson":
            lat += (jt["latency_ms"] - pi["latency_ms"]) / 1000
            kib += (jt["overhead_bytes"] - pi["overhead_bytes"]) / 1024
            j += jt["energy_j"] - pi["energy_j"]
        out.append((lat, kib, j))
    return np.array(out)


def policies(set_name):
    recs, _ = SETS[set_name]
    o = deployed(recs)
    rows = {
        "Fixed-Termination@M5": (["m5_a"] * N, dict()),
        "Fixed-Termination@Pi": (["pi_a"] * N, dict()),
        "Fixed-Termination@Jetson": (["jetson"] * N, dict()),
        "Direct@Pi": (["pi_a"] * N, dict(direct=True)),
        "Direct@Jetson": (["jetson"] * N, dict(direct=True)),
        f"Confidence-Only ({C1},{C2})": (conf_only(recs), dict()),
        "FrugalGPT-inspired, cost-matched": (frugal(recs, "cost-matched"), dict()),
    }
    if PICKS["quality-constrained"] is not None:
        rows["FrugalGPT-inspired, quality-constrained"] = (frugal(recs, "quality-constrained"), dict())
    rows.update({
        "Primary-Only Routing": (primary_only(recs), dict()),
        "M5Stack--Pi Cascade": ([t if t != "jetson" else "pi_a" for t in o], dict(aux=True)),
        "M5Stack--Jetson Cascade": (["m5_a" if t == "m5_a" else "jetson" for t in o], dict(skip=True)),
        "Consistency-Aware Routing (Ours)": (o, dict(aux=True)),
        "Quality--Cost Reference": (reference(set_name), dict()),
    })
    return rows


def evaluate(set_name):
    _, QS = SETS[set_name]
    out = {}
    for name, (tiers, kw) in policies(set_name).items():
        sat = np.array([QS[i][t] >= Q_TH for i, t in zip(ids, tiers)])
        c = skip_pi_costs(tiers) if kw.get("skip") else per_image(list(tiers), aux=kw.get("aux", False), direct=kw.get("direct", False))
        out[name] = (sat, c, list(tiers))
    return out


def mcnemar(a, b):
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0), n10, n01


RNG = np.random.default_rng(20261202)
W = np.stack([np.bincount(RNG.integers(N, size=N), minlength=N) for _ in range(2000)])  # image-paired bootstrap


def ci_pp(a, b):
    v = 100 * (W @ (a.astype(float) - b.astype(float))) / N
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def ci_rel(a, b):
    v = 100 * ((W @ a) / (W @ b) - 1)
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def permutation(set_name, tiers, B=5000, seed=20261202):
    """Fixed-count permutation: shuffle the policy's own tier labels across images (counts preserved)."""
    _, QS = SETS[set_name]
    q = np.array([[QS[i][t] >= Q_TH for t in TIERS] for i in ids], dtype=float)
    e = np.stack([per_image([t] * N, aux=True)[:, 2] for t in TIERS], axis=1)  # energy incl. auxiliary devices
    code = np.array([TIERS.index(t) for t in tiers])
    rows = np.arange(N)
    obs_q, obs_e = q[rows, code].mean(), e[rows, code].mean()
    rng = np.random.default_rng(seed)
    sims_q, sims_e = np.empty(B), np.empty(B)
    for b in range(B):
        p = rng.permutation(code)
        sims_q[b], sims_e[b] = q[rows, p].mean(), e[rows, p].mean()
    pval = (1 + np.sum(sims_q >= obs_q - 1e-12)) / (B + 1)
    return obs_q, sims_q, pval, obs_e, sims_e.mean()


# ---------------------------------------------------------------- report
R = {s: evaluate(s) for s in SETS}
print(f"{DATASET.upper()} held-out {N} images: every policy routed and scored on the earlier all-tier answers only")
o_run = R["run"]["Consistency-Aware Routing (Ours)"][2]
print(f"checks: deployed routers reproduce the live run's routes on its answers: {sum(a == b for a, b in zip(o_run, ours))}/{N}; "
      f"FrugalGPT-inspired scorers identical to learned_cascade.py: {same}; thresholds cost-matched {PICKS['cost-matched'][2:4]}, "
      f"quality-constrained {PICKS['quality-constrained'][2:4] if PICKS['quality-constrained'] is not None else 'none'}; "
      f"Confidence-Only ({C1},{C2})")
so, co, to = R["earlier"]["Consistency-Aware Routing (Ours)"]
print(f"\n{'Method':42s} | {'run set':>7s} | {'earlier answer set (this replay)':^56s} | Ours minus method, earlier set")
print(f"{'':42s} | {'Q-Sat':>7s} | {'Q-Sat':>6s} {'lat s':>6s} {'KiB':>5s} {'J':>6s}   {'M5/Pi/Jet':>11s}  {'same tier':>9s} | Q-Sat pp [95% CI], McNemar p")
for name in R["earlier"]:
    sr = R["run"][name][0]
    s, c, t = R["earlier"][name]
    n = Counter(t)
    tiers = f"{n['m5_a']}/{n['pi_a']}/{n['jetson']}"
    keep = sum(a == b for a, b in zip(t, R["run"][name][2]))
    if name == "Consistency-Aware Routing (Ours)":
        cmp_ = "-"
    else:
        p, n10, n01 = mcnemar(so, s)
        lo, hi = ci_pp(so, s)
        cmp_ = f"{100 * (so.mean() - s.mean()):+5.1f} [{lo:+.1f}, {hi:+.1f}], p={p:.3f} ({n10}/{n01})"
    print(f"{name:42s} | {100 * sr.mean():7.1f} | {100 * s.mean():6.1f} {c[:, 0].mean():6.1f} {c[:, 1].mean():5.0f} {c[:, 2].mean():6.1f}"
          f"   {tiers:>11s}  {keep:>5d}/{N} | {cmp_}")

print("\nOurs relative to Fixed-Termination@Pi on the earlier set (95% image-paired bootstrap CI):")
cf = R["earlier"]["Fixed-Termination@Pi"][1]
for k, m in enumerate(("latency", "communication", "estimated active energy")):
    lo, hi = ci_rel(co[:, k], cf[:, k])
    print(f"  {m:24s} {100 * (co[:, k].mean() / cf[:, k].mean() - 1):+6.1f}% [{lo:+.1f}, {hi:+.1f}]")

print("\nFixed-count permutation test (5,000 assignments preserving the policy's own termination counts; one-sided):")
for set_name in ("run", "earlier"):
    t = R[set_name]["Consistency-Aware Routing (Ours)"][2]
    obs, sims, pval, obs_e, sim_e = permutation(set_name, t)
    n = Counter(t)
    print(f"  {set_name:7s} set: counts {n['m5_a']}/{n['pi_a']}/{n['jetson']}  learned {100 * obs:.2f}%  random mean "
          f"{100 * sims.mean():.2f}% (2.5-97.5%: {100 * np.percentile(sims, 2.5):.2f}-{100 * np.percentile(sims, 97.5):.2f}%, "
          f"max {100 * sims.max():.2f}%)  p={pval:.4f}  | energy learned {obs_e:.1f} J vs random mean {sim_e:.1f} J")
