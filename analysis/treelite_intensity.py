"""Does the scale of TreeLite3D's intensity channel change its result?

TreeLite3D reads intensity, number of returns and return number next to the
coordinates, and maps each of them to value / 127.5 - 1. The converter
(modal/prepare_treelite_data.py) passes our intensity raw: its quartiles over the 22
plots are 24, 53 and 115, against 21549, 25654 and 27150 in the authors' sample plot,
so the model saw values from -0.8 to -0.1 between our quartiles (-0.6 at the median)
where the authors' sample gives values near 200.
modal/run_treelite.py::intensity_check measures these quartiles and runs the check.

The check runs the released setting and t4_p30 on three versions of the same clouds:
raw, rescaled so that its first and third quartiles match the authors', and replaced
by the authors' median, which keeps the channel in range but removes its information.
Each setting has two runs on the raw clouds. Two runs of one input differ, because
TreeLite3D's tester keeps one random point per 0.12 m cell and sets no random seed,
and that difference is the yardstick.

Where each run comes from:
  released_raw, t4_p30_raw   the published runs, from the sweep of 19 September 2026
  released_raw_batch,        a separate batch of the released setting run the same
  released_quartiles,        day on the three versions of the clouds
  released_constant
  t4_p30_raw_repeat,         run on 27 December 2026, with TreeLite3D pinned to the
  t4_p30_quartiles,          same commit
  t4_p30_constant
Each variant is compared with both raw runs of its setting, and the two raw runs with
each other.

Scoring is the protocol of analysis/treelite_results.py (crop to the inventoried region,
greedy one-to-one matching within 3.5 m, plot bootstrap stratified by site) plus the
uniform chance floor of analysis/chance_floor.py. The floor is a 40-draw estimate, as
there, with random numbers fixed per plot, so two runs with the same number of
detections in a plot get the same draws there; for
the published t4_p30 run it can differ from results/chance_floor.json by a few
thousandths, because the draws are not the same ones.

Usage: python3 analysis/treelite_intensity.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.environ.get("TREELEARN_ROOT") or os.path.dirname(BASE)
sys.path.insert(0, os.path.join(BASE, "modal"))
sys.path.insert(0, HERE)
import treelite_results as TR  # noqa: E402
from chance_floor import uniform_recall  # noqa: E402
from evaluation_core import SITES, draw_plots, region, results_path  # noqa: E402
from treelite_settings import CHOSEN, COMMIT, RELEASED, SETTINGS  # noqa: E402

DIR = os.path.join(ROOT, "treelite_output", "intensity_check")
D = 3.5
NB = 2000
KEYS = [f"{s}/{p}" for s, _, ps in SITES for p in ps]
SITE_OF = [k.split("/")[0] for k in KEYS]
# label: (setting, intensity, when it was run)
SWEEP, BATCH, LATER = ("19 September 2026, the published run of the sweep",
                       "19 September 2026, separate batch of the released setting",
                       "27 December 2026")
RUNS = {
    "released_raw": (RELEASED, "raw", SWEEP),
    "released_raw_batch": (RELEASED, "raw", BATCH),
    "released_quartiles": (RELEASED, "quartiles", BATCH),
    "released_constant": (RELEASED, "constant", BATCH),
    "t4_p30_raw": (CHOSEN, "raw", SWEEP),
    "t4_p30_raw_repeat": (CHOSEN, "raw", LATER),
    "t4_p30_quartiles": (CHOSEN, "quartiles", LATER),
    "t4_p30_constant": (CHOSEN, "constant", LATER),
}


def per_plot(det):
    """TP, ND and NR per plot, with the same crop and matching as the sweep."""
    rows = {}
    for k in KEYS:
        s, p = k.split("/")
        d = det[f"{s}_{p}"]  # every plot must be there, even with no detection
        if str(d.get("error", "")).startswith("0 labels"):
            d = dict(x=[], y=[])  # an older extraction marked empty plots this way
        assert "error" not in d, (k, d)
        x, y = np.array(d.get("x", [])), np.array(d.get("y", []))
        ref = TR.ref_of(s, p)
        ins = region(ref).contains_points(np.c_[x, y]) if len(x) else np.zeros(0, bool)
        ok = TR.greedy_pairs(x[ins], y[ins], ref["x"], ref["y"], D)
        rows[k] = dict(TP=len(ok), ND=int(ins.sum()), NR=len(ref["x"]), n_instances=len(x))
    return rows


def chance(rows, seed=0):
    """Trees a uniform detector recovers per plot, with each run's number of detections.

    The random numbers depend only on the plot, so two runs with the same number of
    detections in a plot get the same floor there."""
    out = {}
    for i, k in enumerate(KEYS):
        s, p = k.split("/")
        ref = TR.ref_of(s, p)
        rng = np.random.default_rng([seed, i])
        out[k] = uniform_recall(rows[k]["ND"], region(ref), ref, D, rng)
    return out


def recall_difference(a, b, seed=0):
    """Pooled recall of b minus a, plots resampled in pairs within each site."""
    rng = np.random.default_rng(seed)

    def recall(rows, idx):
        return (sum(rows[KEYS[i]]["TP"] for i in idx)
                / sum(rows[KEYS[i]]["NR"] for i in idx))

    obs = recall(b, range(len(KEYS))) - recall(a, range(len(KEYS)))
    boot = []
    for _ in range(NB):
        i = draw_plots(SITE_OF, rng)
        boot.append(recall(b, i) - recall(a, i))
    by_site = {}
    for s, name, _ in SITES:
        idx = [j for j, site in enumerate(SITE_OF) if site == s]
        by_site[name] = round(recall(b, idx) - recall(a, idx), 3)
    return dict(difference=round(obs, 3),
                ci=[round(float(np.percentile(boot, 2.5)), 3),
                    round(float(np.percentile(boot, 97.5)), 3)],
                by_site=by_site)


def main():
    out = {"D": D, "treelite_commit": COMMIT,
           "options": {RELEASED: SETTINGS[RELEASED], CHOSEN: SETTINGS[CHOSEN]},
           "intensity_channel": json.load(open(os.path.join(DIR, "intensity_statistics.json"))),
           "chance_note": ("40-draw estimate with random numbers fixed per plot; for the "
                           "published t4_p30 run it can differ from chance_floor.json by "
                           "a few thousandths"),
           "runs": {}}
    rows = {}
    for label, (setting, intensity, when) in RUNS.items():
        det = json.load(open(os.path.join(DIR, f"detections_{label}.json")))
        rows[label] = per_plot(det)
        tp0 = chance(rows[label])
        res = {"setting": setting, "intensity": intensity, "run": when,
               "n_instances": sum(r["n_instances"] for r in rows[label].values())}
        groups = [(n, [f"{s}/{p}" for p in ps]) for s, n, ps in SITES] + [("Both", KEYS)]
        for name, ks in groups:
            v = TR.aggregate([rows[label][k] for k in ks], sites=[k.split("/")[0] for k in ks])
            v = {m: v[m] for m in ("TP", "ND", "NR", "recall", "recall_ci",
                                   "precision", "f1", "f1_ci")}
            v["chance_recall"] = round(sum(tp0[k] for k in ks) / v["NR"], 3)
            v["excess"] = round(v["recall"] - v["chance_recall"], 3)
            res[name] = v
        out["runs"][label] = res

    # recall of each run minus a raw run of the same setting. The plot bootstrap
    # intervals do not include the variation between runs; the raw pairs measure it.
    pairs = [("released_raw", "released_raw_batch"),
             ("released_raw_batch", "released_quartiles"),
             ("released_raw_batch", "released_constant"),
             ("released_raw", "released_quartiles"), ("released_raw", "released_constant"),
             ("t4_p30_raw", "t4_p30_raw_repeat"),
             ("t4_p30_raw", "t4_p30_quartiles"), ("t4_p30_raw", "t4_p30_constant"),
             ("t4_p30_raw_repeat", "t4_p30_quartiles"),
             ("t4_p30_raw_repeat", "t4_p30_constant")]
    out["recall_differences"] = {f"{b} - {a}": recall_difference(rows[a], rows[b])
                                 for a, b in pairs}

    # the two published runs must give the published scores
    sweep = json.load(open(results_path("treelite_evaluation.json")))
    check = {}
    for label, key in (("released_raw", "default"), ("t4_p30_raw", "oracle")):
        got, ref = out["runs"][label]["Both"], sweep[key]["Both"]
        check[label] = all(got[m] == ref[m] for m in ("TP", "ND", "NR", "recall", "f1"))
    out["reproduces_published"] = check
    assert all(check.values()), check

    json.dump(out, open(os.path.join(ROOT, "treelite_intensity.json"), "w"), indent=2)
    print(f"{'run':20} {'inst':>5} {'ND':>5} {'TP':>4} {'recall':>6} {'95% CI':>15} "
          f"{'prec.':>6} {'F1':>6} {'chance':>6} {'excess':>6}")
    for label, r in out["runs"].items():
        b = r["Both"]
        print(f"{label:20} {r['n_instances']:>5} {b['ND']:>5} {b['TP']:>4} {b['recall']:>6.3f} "
              f"{str(b['recall_ci']):>15} {b['precision']:>6.3f} {b['f1']:>6.3f} "
              f"{b['chance_recall']:>6.3f} {b['excess']:>6.3f}")
    print()
    for k, v in out["recall_differences"].items():
        sites = "  ".join(f"{n} {d:+.3f}" for n, d in v["by_site"].items())
        print(f"recall {k:42} {v['difference']:+.3f} {str(v['ci']):16} {sites}")
    print(f"\nreproduces the published runs: {check}")
    print("saved to treelite_intensity.json")


if __name__ == "__main__":
    main()
