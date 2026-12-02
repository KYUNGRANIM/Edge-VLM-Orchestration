#!/usr/bin/env python3
"""Reference-guided and current-response Q-Sat targets compared with the Stage 2 training images also held fixed (MEDIC).

    python3 analysis/main_results/supervision_targets_matched.py

supervision_targets.py trains each pair of models with its own recipe: the FrugalGPT-inspired Stage 2 scorer on all
5,526 profiling images, and the reference-guided Stage 2 router, as for the deployed routers, on the images whose
reference tier is Pi or Jetson. The two Stage 2 models therefore differ in their training images, and in the TF-IDF
vocabulary fitted on those images, as well as in their training target. This script

  1. prints the training images and the TF-IDF vocabulary size of each model of supervision_targets.py;
  2. trains a control: the FrugalGPT-inspired Stage 2 scorer on the same images as the reference-guided Stage 2
     router (Stage 1 already uses the same images for both), so that the two cascades have identical training
     images, TF-IDF vocabularies and one-hot encodings at both stages and differ only in the training target;
  3. compares the reference-guided routers with this control on the 600 held-out images, with the scoring, cost
     accounting, tests and bootstrap weights of supervision_targets.py.

The reference decision at Stage 2 is defined only for images whose reference tier is Pi or Jetson, so the control
restricts the FrugalGPT-inspired scorer to those images instead of extending the reference-guided router to all
images. A replay on stored answers, not a device run; no model or cutoff was chosen with held-out quality scores.
"""
import contextlib
import io
import runpy
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")  # scikit-learn version notice when the base scripts load the stored routers
HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(str(HERE / "supervision_targets.py"))
Scorer, routes, per_image, pans, held = (G[k] for k in ("Scorer", "routes", "per_image", "pans", "held"))
pass1, pass2, ref1, idx2 = (G[k] for k in ("pass1", "pass2", "ref1", "idx2"))
q1, q2, r1, r2 = (G[k] for k in ("q1", "q2", "r1", "r2"))
P, C, compare, qsat, near, quality, TIERS = (G[k] for k in ("P", "C", "compare", "qsat", "near", "quality", "TIERS"))
FIXED, REF = "FrugalGPT-inspired, fixed 0.50 thresholds", "Reference-guided LR routers, 0.50 cutoffs"
CONTROL = "FrugalGPT-inspired, fixed 0.50 thresholds, Stage 2 trained on the reference-guided images"


def same_features(a, b):
    """identical TF-IDF vocabulary and weights, and identical one-hot categories"""
    return (a.tf.vocabulary_ == b.tf.vocabulary_ and np.array_equal(a.tf.idf_, b.tf.idf_)
            and all(np.array_equal(x, y) for x, y in zip(a.oh.categories_, b.oh.categories_)))


# ---- control: the FrugalGPT-style Stage 2 scorer on the images used for the reference-guided Stage 2 router
q2c = Scorer(True).fit([pans["pi_a"][j] for j in idx2], pass2[idx2])
assert same_features(q1, r1) and same_features(q2c, r2) and not same_features(q2, r2)

print("1. TRAINING IMAGES AND TF-IDF VOCABULARIES (profiling set)")
print(f"  Stage 1, FrugalGPT-style scorer:   {len(pass1)} images, {len(q1.tf.vocabulary_)} terms")
print(f"  Stage 1, reference-guided router:  {len(ref1)} images, {len(r1.tf.vocabulary_)} terms (same images; identical features: {same_features(q1, r1)})")
print(f"  Stage 2, FrugalGPT-style scorer:   {len(pass2)} images, {len(q2.tf.vocabulary_)} terms")
print(f"  Stage 2, reference-guided router:  {len(idx2)} images (reference tier Pi or Jetson), {len(r2.tf.vocabulary_)} terms "
      f"(identical features to the FrugalGPT-style scorer: {same_features(q2, r2)})")
print(f"  Stage 2, control scorer:           {len(idx2)} images (the same images), {len(q2c.tf.vocabulary_)} terms "
      f"(identical features to the reference-guided router: {same_features(q2c, r2)})")
print(f"  Pi answers passing Q-Sat: {100 * pass2.mean():.1f}% of all images, {100 * pass2[idx2].mean():.1f}% of the {len(idx2)} images")

control = list(routes(q1.score(held["m5_a"]), q2c.score(held["pi_a"]), 0.5, 0.5))
P[CONTROL] = (control, False)
C[CONTROL] = per_image(control, aux=False)

print("\n2. HELD-OUT 600 IMAGES (run answer set, Table I cost accounting)")
print(f"  {'Policy':90s} {'Q-Sat':>6} {'within tol.':>11} {'mean Q':>7} {'lat s':>6} {'KiB':>5} {'J':>7}   M5/Pi/Jet")
for k in (FIXED, CONTROL, REF):
    t, c = P[k][0], C[k].mean(0)
    n = [sum(x == z for x in t) for z in TIERS]
    print(f"  {k:90s} {100 * qsat(t).mean():6.1f} {100 * near(t).mean():11.1f} {quality(t).mean():7.3f} "
          f"{c[0]:6.1f} {c[1]:5.0f} {c[2]:7.1f}   {n[0]}/{n[1]}/{n[2]}")

print("\n3. PAIRED COMPARISONS (95% image-paired bootstrap intervals, 2,000 resamples)")
compare(REF, CONTROL)
compare(CONTROL, FIXED)
