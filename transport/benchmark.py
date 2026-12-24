"""Summarize the thirteen-loss benchmark from ../results/paper into ../results/transport/benchmark.json.

usage: python benchmark.py
"""
import csv
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "..", "results", "paper")
OUT = os.path.join(HERE, "..", "results", "transport", "benchmark.json")
LOW = ("6.2", "7.7", "8.6", "11.2", "12.7")
BANDS = ("3.3",) + LOW
BINS, WIDTH = 166, 11.81
TERMS = ("SAM", "Cosine", "PeakPreservation")


def rows(name):
    with open(os.path.join(PAPER, name), newline="") as f:
        return list(csv.DictReader(f))


def summarize():
    out = {r["Loss"]: {"region_w1": float(r["Low_Region"]) * BINS * WIDTH, "region_emd": float(r["Low_Region"]),
                       "window_emd": float(r["Low_UIB"]), "f1": {}, "presence": {}, "placement": {}, "recall": {}, "missed": {},
                       "false": {}} for r in rows("uib_region_emd_raw.csv")}
    for r in rows("uib_region_jsd_raw.csv"):
        out[r["Loss"]].update(region_jsd=float(r["Low_Region"]), window_jsd=float(r["Low_UIB"]))
    for r in rows("real_conditional_F1.csv"):
        out[r["Loss"]]["f1"][r["Band"]] = float(r["mean_F1"])
    for r in rows("nan_breakdown_all_losses.csv"):
        both, missed, false = (int(r[k]) for k in ("both_have_peaks", "missed_detection", "hallucination"))
        d, b = out[r["Loss"]], r["Band"]
        d["presence"][b], d["placement"][b] = both / (both + missed + false), float(r["mean_F1"])
        d["recall"][b], d["missed"][b], d["false"][b] = both / (both + missed), missed, false
    for d in out.values():
        d["mean_f1"] = float(np.mean([d["f1"][b] for b in LOW]))
    return out


def hybrid_changes():
    """Relative change of the single-network JSD against the primary loss with the same rescaling."""
    runs = {}
    for r in rows("all_seed_results.csv"):
        if r["Alpha"] not in ("0.3", "0.5", "0.7"):
            continue
        runs.setdefault((r["Loss_Type"], float(r["Alpha"]), r["Frequency"]), []).append(float(r["JSD"]))
    out = []
    for primary in ("EMD", "JSD"):
        for term in TERMS:
            for alpha in (0.3, 0.5, 0.7):
                for half in ("low", "high"):
                    a = np.mean(runs[(f"{primary}_{term}", alpha, half)])
                    b = np.mean(runs[(f"{primary}_Smoothness", alpha, half)])
                    out.append(dict(primary=primary, term=term, alpha=alpha, half=half, change=float(a / b - 1)))
    return out


def main():
    losses = summarize()
    worst = max(abs(d["presence"][b] * d["placement"][b] - d["f1"][b]) for d in losses.values() for b in BANDS)
    share = {b: float(np.log(losses["JSD"]["presence"][b] / losses["EMD"]["presence"][b])
                      / np.log(losses["JSD"]["f1"][b] / losses["EMD"]["f1"][b])) for b in LOW}
    json.dump(dict(losses=losses, presence_share=share, hybrids=hybrid_changes()), open(OUT, "w"), indent=1)
    print("largest error of F1 = presence x placement: %.1e" % worst)
    print("share of the JSD advantage from presence:", {b: round(v, 2) for b, v in share.items()})
    for name, d in sorted(losses.items(), key=lambda t: -t[1]["mean_f1"]):
        print("%-22s W1 %.1f  JSD %.3f  window EMD %.3f  window JSD %.3f  F1 %s  mean %.3f" % (
            name, d["region_w1"], d["region_jsd"], d["window_emd"], d["window_jsd"], " ".join("%.3f" % d["f1"][b] for b in BANDS), d["mean_f1"]))


if __name__ == "__main__":
    main()
