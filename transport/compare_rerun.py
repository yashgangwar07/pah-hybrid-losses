"""Compare a network trained with train_networks.py with the stored results of the paper.

The random numbers differ from those of the compiled trainer, so the values agree within the scatter between
networks and not digit by digit.

usage: python compare_rerun.py runs/my_W1 W1 runs/my_TV TV"""
import json
import os
import sys
import numpy as np
import core

STORED = {"W1": "M_emd", "TV": "M_tv", "CRAMER": "M_cdfp2", "MSE": "M_mse", "KL": "M_kl", "JSD": "M_jsd"}
SHOW = (("w1", "distance W1 (cm-1), smaller is better", 1), ("skill", "line skill, larger is better", 2),
        ("recall", "share of true lines found", 2), ("precision", "share of predicted lines that are real", 2),
        ("resolution", "resolution (cm-1), smaller is better", 0))


def main():
    data = core.Data("low")
    basis = core.cosine_basis(data.N)
    partners = core.stranger_pairs(data.Cte, data.graph)
    stored = json.load(open(os.path.join(core.HERE, "..", "results", "transport", "pah_low_measures.json")))
    pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
    if not pairs:
        raise SystemExit(__doc__)
    for run, loss in pairs:
        P = np.fromfile(run + ".pred", np.float32).reshape(-1, data.N)[len(data.Yva):][data.rows].astype(float)
        mine = dict(core.line_skill(P, data.Yte, partners), w1=core.w1(P, data.Yte).mean(),
                    resolution=core.resolution(P, data.Yte, data.mean, basis, data.span))
        paper = [v for k, v in sorted(stored.items()) if k.startswith(STORED[loss] + "_s")]
        print(f"\n{run}, trained on {loss}; {len(paper)} stored networks")
        print(f"{'measure':<42}{'yours':>9}{'paper, lowest to highest':>28}")
        for key, label, digits in SHOW:
            v = [s[key] for s in paper]
            print(f"{label:<42}{mine[key]:>9.{digits}f}{f'{min(v):.{digits}f} to {max(v):.{digits}f}':>28}")


if __name__ == "__main__":
    main()
