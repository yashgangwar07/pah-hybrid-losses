"""
Tables S4 and V, band-level tests, and the minimal model of Appendix B from the released result tables.

Needs only the tables in results/paper; no data or models.

Usage
-----
python reproduce_new_analyses.py results/paper results/derived
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar, minimize

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("results_dir", nargs="?", default=".", help="folder holding the released result tables")
_ap.add_argument("output_dir", nargs="?", default="reproduced", help="folder for the derived tables")
_args = _ap.parse_args()
DATA = Path(_args.results_dir)
OUT = Path(_args.output_dir)
OUT.mkdir(parents=True, exist_ok=True)
N_TEST = 1515
EMD_FAM = ["EMD", "EMD_SAM", "EMD_Cosine", "EMD_PeakPreservation", "EMD_Smoothness", "Sinkhorn_EMD"]
JSD_FAM = ["JSD", "JSD_SAM", "JSD_Cosine", "JSD_PeakPreservation", "JSD_Smoothness"]
AUX = ["SAM", "Cosine", "PeakPreservation", "Smoothness"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def load():
    nb = pd.read_csv(DATA / "nan_breakdown_all_losses.csv")
    f1 = pd.read_csv(DATA / "real_conditional_F1.csv")
    seeds = pd.read_csv(DATA / "all_seed_results.csv")
    seeds["Alpha"] = seeds["Alpha"].astype(str)
    f1["SE"] = f1["std_F1"] / np.sqrt(N_TEST - f1["nan_count"])
    return nb, f1, seeds


def decomposition(nb, f1):
    d = nb.rename(columns={"both_have_peaks": "TP", "missed_detection": "FN",
                           "hallucination": "FP", "correct_absence": "TN", "mean_F1": "Q"})
    d["D"] = d.TP / (d.TP + d.FN + d.FP)
    d["recall"] = d.TP / (d.TP + d.FN)
    d["false_presence_rate"] = d.FP / (d.FP + d.TN)
    d["F1_cond"] = d.D * d.Q
    m = d.merge(f1[["Loss", "Band", "mean_F1"]], on=["Loss", "Band"])
    err = float((m.F1_cond - m.mean_F1).abs().max())
    D = d.pivot(index="Loss", columns="Band", values="D")
    Q = d.pivot(index="Loss", columns="Band", values="Q")
    share = {}
    for b in D.columns:
        lD = np.log(D.loc["JSD", b] / D.loc["EMD", b])
        lQ = np.log(Q.loc["JSD", b] / Q.loc["EMD", b])
        share[b] = 100 * lD / (lD + lQ)
    summary = pd.DataFrame({
        "D_spread": D.max() / D.min(),
        "Q_spread": Q.max() / Q.min(),
        "D_share_of_JSD_EMD_gap_pct": pd.Series(share),
    })
    fam = []
    for name, members in [("JSD family", JSD_FAM), ("EMD family", EMD_FAM)]:
        s = d[d.Loss.isin(members)].groupby("Band")[["TP", "FN", "FP", "TN"]].sum()
        fam.append(pd.DataFrame({"family": name, "recall": s.TP / (s.TP + s.FN),
                                 "false_presence_rate": s.FP / (s.FP + s.TN)}))
    d.to_csv(OUT / "table5_decomposition_all_losses.csv", index=False)
    summary.to_csv(OUT / "table5_spread_and_gap_share.csv")
    pd.concat(fam).to_csv(OUT / "family_recall_false_presence.csv")
    return err, summary, int(((d.FN > d.FP) & (d.Band != 3.3)).sum())


def single_model_asymmetry(seeds):
    rows = []
    for fam in ["EMD", "JSD"]:
        for aux in AUX:
            loss = f"{fam}_{aux}"
            for region in ["low", "high"]:
                for metric in ["JSD", "HD"]:
                    base = seeds[(seeds.Loss_Type == f"{fam}_Baseline") & (seeds.Frequency == region)][metric].values
                    for alpha in sorted(seeds[seeds.Loss_Type == loss].Alpha.unique()):
                        h = seeds[(seeds.Loss_Type == loss) & (seeds.Alpha == alpha) & (seeds.Frequency == region)][metric].values
                        diff = h.mean() - base.mean()
                        sd_h = h.std(ddof=1) if len(h) > 1 else base.std(ddof=1)
                        se = np.sqrt(base.var(ddof=1) / len(base) + sd_h ** 2 / len(h))
                        rows.append(dict(family=fam, loss=loss, aux=aux, alpha=alpha, region=region,
                                         metric=metric, n_seeds=len(h), diff=diff, t=diff / se))
    r = pd.DataFrame(rows)
    r["improves"] = r["diff"] < 0
    r["resolved_better"] = (r["diff"] < 0) & (r.t < -2)
    r["resolved_worse"] = (r["diff"] > 0) & (r.t > 2)
    per_loss = (r.groupby("loss", sort=False)[["improves", "resolved_better", "resolved_worse"]]
                .sum().astype(int).rename(columns={"improves": "improves_of_12"}))
    r.to_csv(OUT / "table6_single_model_cells.csv", index=False)
    per_loss.to_csv(OUT / "table6_single_model_counts.csv")
    return per_loss


def band_level(f1):
    P = f1.pivot(index="Loss", columns="Band", values="mean_F1")
    S = f1.pivot(index="Loss", columns="Band", values="SE")
    zf = lambda a, b, band: (P.loc[a, band] - P.loc[b, band]) / np.hypot(S.loc[a, band], S.loc[b, band])
    hyb = [dict(loss=f"{fam}_{aux}", control=fam, band=b, z=zf(f"{fam}_{aux}", fam, b))
           for fam in ["EMD", "JSD"] for aux in AUX for b in P.columns]
    hyb = pd.DataFrame(hyb)
    hyb["p"] = 2 * stats.norm.sf(hyb.z.abs())
    hyb["holm_48"] = holm(hyb.p)
    vs_jsd = pd.DataFrame([dict(loss=L, band=b, z=zf(L, "JSD", b)) for b in P.columns for L in P.index if L != "JSD"])
    vs_jsd["p"] = 2 * stats.norm.sf(vs_jsd.z.abs())
    vs_jsd["holm_72"] = holm(vs_jsd.p)
    hyb.to_csv(OUT / "table7_band_level_hybrid_tests.csv", index=False)
    vs_jsd.to_csv(OUT / "band_level_vs_baseline_JSD_holm72.csv", index=False)
    return hyb, vs_jsd


FAMILY_MEMBERS = {
    "EMD": ["EMD_Baseline", "EMD_SAM", "EMD_Cosine", "EMD_PeakPreservation", "EMD_Smoothness"],
    "JSD": ["JSD_Baseline", "JSD_SAM", "JSD_Cosine", "JSD_PeakPreservation", "JSD_Smoothness"],
}


def largest_family_seed_sd(seeds, fam, region, metric):
    sub = seeds[(seeds.Frequency == region) & (seeds.Loss_Type.isin(FAMILY_MEMBERS[fam]))]
    g = sub.groupby(["Loss_Type", "Alpha"])[metric]
    return float(g.std(ddof=1)[g.count() >= 3].max())


def matched_control_region(seeds):
    rows = []
    for fam in ["EMD", "JSD"]:
        for aux in ["SAM", "Cosine", "PeakPreservation"]:
            loss = f"{fam}_{aux}"
            for alpha in ["0.3", "0.5", "0.7"]:
                for region in ["low", "high"]:
                    for metric in ["JSD", "HD"]:
                        sel = lambda L: seeds[(seeds.Loss_Type == L) & (seeds.Alpha == alpha) & (seeds.Frequency == region)][metric].values
                        h, c = sel(loss), sel(f"{fam}_Smoothness")
                        sh = h.std(ddof=1) if len(h) > 1 else np.nan
                        sc = c.std(ddof=1) if len(c) > 1 else np.nan
                        if np.isnan(sh) and np.isnan(sc):
                            sh = sc = largest_family_seed_sd(seeds, fam, region, metric)
                        elif np.isnan(sh):
                            sh = sc
                        elif np.isnan(sc):
                            sc = sh
                        diff = h.mean() - c.mean()
                        t = diff / np.sqrt(sh ** 2 / len(h) + sc ** 2 / len(c))
                        rows.append(dict(family=fam, loss=loss, alpha=alpha, region=region, metric=metric,
                                         n_hybrid=len(h), n_control=len(c), diff=diff, t=t))
    r = pd.DataFrame(rows)
    r["improves"] = r["diff"] < 0
    r["resolved_better"] = (r["diff"] < 0) & (r.t < -2)
    r["resolved_worse"] = (r["diff"] > 0) & (r.t > 2)
    per_loss = (r.groupby("loss", sort=False)[["improves", "resolved_better", "resolved_worse"]]
                .sum().astype(int).rename(columns={"improves": "improves_of_12"}))
    r.to_csv(OUT / "table6_matched_control_cells.csv", index=False)
    per_loss.to_csv(OUT / "table6_matched_control_counts.csv")
    return per_loss


def matched_control_band(f1):
    P = f1.pivot(index="Loss", columns="Band", values="mean_F1")
    S = f1.pivot(index="Loss", columns="Band", values="SE")
    zf = lambda a, b, band: (P.loc[a, band] - P.loc[b, band]) / np.hypot(S.loc[a, band], S.loc[b, band])
    rows = [dict(test="auxiliary term vs matched control EMD_Smoothness (alpha=0.7)", loss=f"EMD_{aux}", band=b,
                 z=zf(f"EMD_{aux}", "EMD_Smoothness", b))
            for aux in ["SAM", "Cosine", "PeakPreservation"] for b in P.columns]
    rows += [dict(test="rescaling alone: EMD_Smoothness vs EMD", loss="EMD_Smoothness", band=b,
                  z=zf("EMD_Smoothness", "EMD", b)) for b in P.columns]
    r = pd.DataFrame(rows)
    r["p"] = 2 * stats.norm.sf(r.z.abs())
    r["holm_24"] = holm(r.p)
    jsd_rescale = max(abs(zf("JSD_Smoothness", "JSD", b)) for b in P.columns)
    r.to_csv(OUT / "table7_band_level_matched_control.csv", index=False)
    return r, jsd_rescale


EPS = 1e-12


def w1(p, y):
    return np.abs(np.cumsum(p) - np.cumsum(y)).sum()


def jsd(p, y):
    m = (p + y) / 2
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log((a + EPS) / (b + EPS)), 0))
    return 0.5 * kl(p, m) + 0.5 * kl(y, m)


def cosine(p, y):
    return 1 - p @ y / (np.linalg.norm(p) * np.linalg.norm(y) + EPS)


def sam(p, y):
    return np.arccos(np.clip(p @ y / (np.linalg.norm(p) * np.linalg.norm(y) + EPS), -1, 1))


def hellinger(p, y):
    return np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(y)) ** 2))


def minimal_model():
    L, a, b, m = 30, 10, 14, 0.15
    y1 = np.zeros(L); y1[a] = 1 - m; y1[b] = m
    y0 = np.zeros(L); y0[a] = 1.0

    def pred(x):
        p = np.zeros(L); p[a] = 1 - x; p[b] = x
        return p

    pis = np.round(np.linspace(0, 1, 201), 4)
    curves = {}
    for name, f in [("EMD", w1), ("JSD", jsd), ("Cosine", cosine), ("SAM", sam), ("Hellinger", hellinger)]:
        xs = []
        for pi in pis:
            obj = lambda x: pi * f(pred(x), y1) + (1 - pi) * f(pred(x), y0)
            xs.append(minimize_scalar(obj, bounds=(0, 1), method="bounded", options={"xatol": 1e-10}).x / m)
        curves[name] = np.array(xs)
    tau = 0.25
    crossings = {k: float(pis[np.argmax(v > tau)]) for k, v in curves.items()}
    q = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    targets = []
    for jbin, qq in zip(range(12, 17), q):
        y = np.zeros(L); y[jbin] = 1
        targets.append((qq, y))
    positional = {}
    for name, f in [("EMD", w1), ("JSD", jsd), ("Cosine", cosine)]:
        obj = lambda z: sum(qq * f(np.exp(z) / np.exp(z).sum(), y) for qq, y in targets)
        best = min((minimize(obj, np.random.default_rng(s).normal(0, 0.1, L), method="L-BFGS-B",
                             options={"maxiter": 40000}) for s in range(6)), key=lambda r: r.fun)
        positional[name] = np.round((np.exp(best.x) / np.exp(best.x).sum())[12:17], 3)
    pd.DataFrame({"pi": pis, **curves}).to_csv(OUT / "fig4a_presence_model.csv", index=False)
    pd.DataFrame({"offset": [-2, -1, 0, 1, 2], "q": q, **positional}).to_csv(OUT / "fig4b_position_model.csv", index=False)
    return crossings, positional


def main():
    nb, f1, seeds = load()
    err, summary, fn_gt_fp = decomposition(nb, f1)
    per_loss = single_model_asymmetry(seeds)
    hyb, vs_jsd = band_level(f1)
    matched = matched_control_region(seeds)
    mband, jsd_rescale = matched_control_band(f1)
    crossings, positional = minimal_model()
    print(f"F1_cond = D x Q, max reconstruction error: {err:.1e}")
    print(f"Loss x low-band cells with misses > hallucinations: {fn_gt_fp} of 65")
    print("\nTable S4 summary\n", summary.round(3).to_string())
    print("\nTable V\n", per_loss.to_string())
    print("\nTable V, matched control (X_Smoothness at the same alpha)\n", matched.to_string())
    print("\nBand level against the matched control, Holm over 24 tests (errors over molecules only)\n",
          mband.pivot(index="loss", columns="band", values="z").round(1).to_string())
    print("Surviving Holm:", mband[mband.holm_24 < 0.05][["loss", "band"]].values.tolist())
    print(f"JSD_Smoothness vs JSD, largest band-level |z|: {jsd_rescale:.2f}")
    print("\nBand-level effects surviving Holm (48 tests)\n",
          hyb[hyb.holm_48 < 0.05][["loss", "band", "z", "holm_48"]].round(4).to_string(index=False))
    print("\n3.3 um vs baseline JSD, Holm over 72 tests\n",
          vs_jsd[(vs_jsd.band == 3.3) & (vs_jsd.holm_72 < 0.05)][["loss", "z", "holm_72"]].round(4).to_string(index=False))
    print("\nMinimal model: first posterior at which predicted band mass exceeds 0.25 m\n", crossings)
    print("\nMinimal model: optimal mass on five bins under positional uncertainty\n",
          {k: v.tolist() for k, v in positional.items()})
    print(f"\nCSV outputs written to {OUT.resolve()}")


if __name__ == "__main__":
    main()
