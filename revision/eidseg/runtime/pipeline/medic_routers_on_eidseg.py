#!/usr/bin/env python3
"""The MEDIC-trained routers replayed on the EIDSeg evaluation, without EIDSeg-specific training.

    python3 revision/eidseg/runtime/pipeline/medic_routers_on_eidseg.py

The EIDSeg policy was trained on EIDSeg profiles. This check asks what the routers trained on MEDIC
(deployment/routers/) would have decided for the same 600 EIDSeg evaluation images. Both sets of routers read the
same routing features, computed from the answers of the EIDSeg live run (Pi answers of the earlier all-tier
collection where the live run did not visit Pi), and both are scored on the run answer set as in results_table.py.
The EIDSeg routers must reproduce the live run's 600 termination tiers; that is printed as a check.
A replay on stored answers: the MEDIC-trained routers were not run on the devices for EIDSeg.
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

warnings.filterwarnings("ignore")  # scikit-learn version notice when loading the stored routers
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(ROOT / "profiling/code/pipeline"))
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(str(HERE / "results_table.py"))
from common import stage1_features, stage2_features  # noqa: E402

ids, run, alltier, Q_RUN, ours = (G[k] for k in ("ids", "run", "alltier", "Q_RUN", "ours"))


def record(i):
    pi = run[i].get("pi") or {}
    return {**run[i]["m5"], "pi_a": pi.get("pi_a") or alltier[i]["pi_a"], "pi_b": pi.get("pi_b") or alltier[i]["pi_b"],
            "pi_a_conf_detail": run[i].get("pi_a_conf_detail") or alltier[i].get("pi_a_conf_detail") or {}}


def route(folder, recs):
    s1, s2 = (joblib.load(folder / f) for f in ("stage1_m5_router.joblib", "stage2_pi_router.joblib"))
    a = s1["model"].predict([[stage1_features(r)[k] for k in s1["feature_keys"]] for r in recs])
    b = s2["model"].predict([[stage2_features(r)[k] for k in s2["feature_keys"]] for r in recs])
    return ["m5_a" if x == 1 else ("pi_a" if z == 1 else "jetson") for x, z in zip(a, b)]


recs = [record(i) for i in ids]
eidseg = route(ROOT / "revision/eidseg/runtime/policies", recs)
medic = route(ROOT / "deployment/routers", recs)
passes = lambda tiers: np.array([Q_RUN[i][t] >= 0.65 for i, t in zip(ids, tiers)])
a, b = passes(medic), passes(ours)
n_eid, n_med = int(np.sum(b & ~a)), int(np.sum(a & ~b))
tiers = lambda t: "/".join(str(Counter(t)[k]) for k in ("m5_a", "pi_a", "jetson"))
print(f"check: the EIDSeg routers reproduce the live run's termination tiers for {sum(x == z for x, z in zip(eidseg, ours))} of {len(ids)} images")
print(f"EIDSeg-trained routers (deployed on EIDSeg): Q-Sat {100 * b.mean():.1f}%, M5/Pi/Jetson {tiers(ours)}")
print(f"MEDIC-trained routers, replayed:             Q-Sat {100 * a.mean():.1f}%, M5/Pi/Jetson {tiers(medic)}")
print(f"difference {100 * (b.mean() - a.mean()):+.1f} pp; exact McNemar p = {binomtest(n_eid, n_eid + n_med, 0.5).pvalue:.2g} "
      f"(passes only with the EIDSeg routers: {n_eid}; only with the MEDIC routers: {n_med})")
