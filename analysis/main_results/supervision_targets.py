#!/usr/bin/env python3
"""Reference-guided targets and current-response Q-Sat targets compared with the routing inputs held fixed (MEDIC).

    python3 analysis/main_results/supervision_targets.py

Our routers are trained on reference termination decisions: an image's reference tier is the earliest tier whose
quality is within the 0.10 tolerance of the best tier's quality. The FrugalGPT-inspired scorers are trained on whether
the current tier's main answer passes Q-Sat (quality >= 0.65). This script

  1. counts how often the two training targets differ on the 5,526 profiling images;
  2. evaluates the FrugalGPT-inspired cascade with fixed 0.50 thresholds at both stages (no threshold selection);
  3. trains logistic-regression routers on the reference decisions with the inputs of the FrugalGPT-inspired scorers
     (main-agent answer text as TF-IDF, category, severity, confidence; no auxiliary agents), fixed 0.50 cutoffs;
     as for the deployed routers, Stage 2 is trained on the images whose reference tier is Pi or Jetson;
  4. compares these policies and the deployed policy on Q-Sat, on the share of returned answers whose quality is
     within the 0.10 tolerance of the best tier's answer for the same image, and on the Table I costs.

Every policy is scored on the run answer set with the Table I cost accounting (learned_cascade.py). Q-Sat and
within-tolerance differences: exact McNemar test and image-paired bootstrap interval; relative cost changes:
image-paired bootstrap interval (2,000 resamples). Items 2 and 3 are replays on stored answers, not device runs,
and none of their models or cutoffs were chosen with held-out quality scores.
"""
import contextlib
import io
import runpy
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

warnings.filterwarnings("ignore")  # scikit-learn version notice when the base scripts load the stored routers
HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path(str(HERE / "learned_cascade.py"))
Scorer, routes, per_image, rows = L["Scorer"], L["routes"], L["per_image"], L["rows"]
pans, qp, y, pids, held, Qr, ids, ours = (L[k] for k in ("pans", "qp", "y", "pids", "held", "Qr", "ids", "ours"))
TIERS = ("m5_a", "pi_a", "jetson")
Q_TH, TOL, N, B = 0.65, 0.10, len(ids), 2000

# ---- 1. the two training targets on the profiling set
ref1 = (y == "m5_a").astype(int)                      # Stage 1 reference decision: terminate at M5
pass1 = qp["m5_a"].astype(int)                        # Stage 1 FrugalGPT-style target: the M5 answer passes Q-Sat
idx2 = np.array([j for j in range(len(pids)) if y[j] != "m5_a"])  # Stage 2 training images of the deployed routers
ref2 = (y[idx2] == "pi_a").astype(int)
pass2 = qp["pi_a"].astype(int)


def target_table(name, ref, passed):
    n = len(ref)
    both, only_pass, only_ref = np.sum((ref == 1) & (passed == 1)), np.sum((ref == 0) & (passed == 1)), np.sum((ref == 1) & (passed == 0))
    print(f"  {name} (n={n}): reference says terminate {ref.sum()} ({100 * ref.mean():.1f}%), answer passes Q-Sat "
          f"{passed.sum()} ({100 * passed.mean():.1f}%)")
    print(f"     targets differ on {only_pass + only_ref} images ({100 * (only_pass + only_ref) / n:.1f}%):")
    print(f"       passes Q-Sat but the reference escalates (a later tier is more than {TOL:.2f} better): "
          f"{only_pass} ({100 * only_pass / n:.1f}%)")
    print(f"       fails Q-Sat but the reference terminates (no later tier is more than {TOL:.2f} better): "
          f"{only_ref} ({100 * only_ref / n:.1f}%)")
    print(f"     targets agree: terminate {both} ({100 * both / n:.1f}%), escalate "
          f"{n - both - only_pass - only_ref} ({100 * (n - both - only_pass - only_ref) / n:.1f}%)")


print("1. TRAINING TARGETS ON THE PROFILING SET")
target_table("Stage 1, all profiling images", ref1, pass1)
target_table("Stage 2, images whose reference tier is Pi or Jetson", ref2, pass2[idx2])

# ---- 2 and 3. the two sets of logistic-regression models, same inputs and cutoffs
q1, q2 = Scorer(True).fit(pans["m5_a"], pass1), Scorer(True).fit(pans["pi_a"], pass2)
fixed = list(routes(q1.score(held["m5_a"]), q2.score(held["pi_a"]), 0.5, 0.5))
r1 = Scorer(True).fit(pans["m5_a"], ref1)
r2 = Scorer(True).fit([pans["pi_a"][j] for j in idx2], ref2)
refguided = list(routes(r1.score(held["m5_a"]), r2.score(held["pi_a"]), 0.5, 0.5))
quality_constrained = next(list(t) for k, (s, c, t) in rows.items() if k.startswith("Learned cascade text+labels, quality"))

best = np.array([max(Qr[i][t] for t in TIERS) for i in ids])
quality = lambda tiers: np.array([Qr[i][t] for i, t in zip(ids, tiers)])
qsat = lambda tiers: quality(tiers) >= Q_TH
near = lambda tiers: quality(tiers) >= best - TOL - 1e-12   # the reference rule of 03_oracle_labels.py

P = {  # name -> (termination tiers, auxiliary agents used)
    "Consistency-Aware Routing (deployed)": (list(ours), True),
    "FrugalGPT-inspired, fixed 0.50 thresholds": (fixed, False),
    "Reference-guided LR routers, 0.50 cutoffs": (refguided, False),
    "FrugalGPT-inspired, quality-constrained": (quality_constrained, False),
}
C = {k: per_image(t, aux=a) for k, (t, a) in P.items()}

print("\n2-4. HELD-OUT 600 IMAGES (run answer set, Table I cost accounting)")
print(f"  {'Policy':44s} {'Q-Sat':>6} {'within tol.':>11} {'mean Q':>7} {'lat s':>6} {'KiB':>5} {'J':>7}   M5/Pi/Jet")
for k, (t, a) in P.items():
    c = C[k].mean(0)
    n = [sum(x == z for x in t) for z in TIERS]
    print(f"  {k:44s} {100 * qsat(t).mean():6.1f} {100 * near(t).mean():11.1f} {quality(t).mean():7.3f} "
          f"{c[0]:6.1f} {c[1]:5.0f} {c[2]:7.1f}   {n[0]}/{n[1]}/{n[2]}")
print(f"  'within tol.': share of returned answers whose quality is within {TOL:.2f} of the best tier's answer for that image")

rng = np.random.default_rng(20261104)
W = np.stack([np.bincount(rng.integers(N, size=N), minlength=N) for _ in range(B)])  # image-paired bootstrap weights


def paired(a, b):
    """difference in percentage points, 95% interval, exact McNemar p, discordant counts"""
    d = a.astype(float) - b.astype(float)
    lo, hi = np.percentile(100 * (W @ d) / N, [2.5, 97.5])
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return f"{100 * d.mean():+.1f} pp [{lo:+.1f}, {hi:+.1f}], McNemar p={p:.3f} ({n10}/{n01})"


def relative(a, b, k):
    lo, hi = np.percentile(100 * ((W @ a[:, k]) / (W @ b[:, k]) - 1), [2.5, 97.5])
    return f"{100 * (a[:, k].mean() / b[:, k].mean() - 1):+.1f}% [{lo:+.1f}, {hi:+.1f}]"


def compare(x, z):
    tx, tz = P[x][0], P[z][0]
    print(f"\n  {x}  minus  {z}")
    print(f"     Q-Sat             {paired(qsat(tx), qsat(tz))}")
    print(f"     within tolerance  {paired(near(tx), near(tz))}")
    d = quality(tx) - quality(tz)
    lo, hi = np.percentile((W @ d) / N, [2.5, 97.5])
    print(f"     mean quality      {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"     latency {relative(C[x], C[z], 0)}   communication {relative(C[x], C[z], 1)}   energy {relative(C[x], C[z], 2)}")
    print(f"     same termination tier for {sum(a == b for a, b in zip(tx, tz))} of {N} images")


print("\nPAIRED COMPARISONS (95% image-paired bootstrap intervals, 2,000 resamples)")
compare("FrugalGPT-inspired, fixed 0.50 thresholds", "Consistency-Aware Routing (deployed)")
compare("Reference-guided LR routers, 0.50 cutoffs", "FrugalGPT-inspired, fixed 0.50 thresholds")
compare("Reference-guided LR routers, 0.50 cutoffs", "Consistency-Aware Routing (deployed)")
compare("Reference-guided LR routers, 0.50 cutoffs", "FrugalGPT-inspired, quality-constrained")
