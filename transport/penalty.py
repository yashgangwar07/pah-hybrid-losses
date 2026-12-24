"""Effect of the weight penalty, of averaging networks, and of retraining, for a transport and a bin-by-bin loss.

usage: python penalty.py RUN_FOLDER
RUN_FOLDER holds the predictions of the trainer (validation spectra first, then test spectra).
"""
import itertools
import json
import os
import sys
import numpy as np
import core

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "transport", "penalty.json")
PENALTY = (("0", "M_"), ("1", "P_"), ("3.33", "Q3_"), ("10", "Q10_"))


def main(folder):
    data = core.Data("low")
    basis, mean = core.cosine_basis(data.N), data.mean
    partners = core.stranger_pairs(data.Cte, data.graph)
    read = lambda s: np.fromfile(f"{folder}/{s}.pred", np.float32).reshape(-1, data.N)[len(data.Yva):].astype(float)
    runs = lambda stem: [f"{stem}_s{i}" for i in range(9) if os.path.exists(f"{folder}/{stem}_s{i}.pred")]

    def measure(P):
        P = core.normalize(P)
        band = core.band_recall(P, data)
        r = {b: v[0] for b, v in band.items()}
        return dict(fine=float(core.recovered_fraction(P, data.Yte, mean, basis)[64:].mean()), w1=float(core.w1(P, data.Yte).mean()),
                    recall=r, f1={b: v[1] for b, v in band.items()}, mean_recall=float(np.mean(list(r.values()))), skill=float(core.line_skill(P, data.Yte, partners)["skill"]))

    out = dict(penalty={}, averaging={})
    for loss in ("emd", "tv", "jsd"):
        names = runs(f"M_{loss}")
        single = [measure(read(s)) for s in names]
        out["averaging"][loss] = dict(networks=len(names), single=single, average=measure(np.mean([core.normalize(read(s)) for s in names], 0)))
        a = out["averaging"][loss]
        print(loss, len(names), "single", {b: round(float(np.mean([m["recall"][b] for m in single])), 2) for b in core.BANDS if b in single[0]["recall"]},
              "average", {b: round(v, 2) for b, v in a["average"]["recall"].items()}, "skill %.2f %.2f" % (np.mean([m["skill"] for m in single]), a["average"]["skill"]))
    for loss in ("emd", "jsd"):
        for size, stem in PENALTY:
            m = [measure(read(s)) for s in runs(stem + loss)]
            out["penalty"][f"{loss} {size}"] = m
            print(loss, size, len(m), "fine", [round(x["fine"], 3) for x in m], "recall", [round(x["mean_recall"], 3) for x in m],
                  "W1", [round(x["w1"], 1) for x in m], "skill", [round(x["skill"], 2) for x in m])
    for loss in ("emd", "jsd"):
        names = runs(f"P_{loss}")
        S = {n: core.normalize(read(n)) for n in names}
        f1 = [[v[1] for v in core.band_recall(np.mean([S[n] for n in t], 0), data).values()] for t in itertools.combinations(names, 3)]
        parts = [[v[1] for v in core.band_recall(np.mean([S[n] for n in names[i:i + 3]], 0), data).values()] for i in range(0, len(names) - 2, 3)]
        out.setdefault("retraining", {})[loss] = dict(networks=len(names), triples=f1, disjoint=parts)
        print(loss, len(names), "networks,", len(f1), "averages of three: F1 min", np.round(np.min(f1, 0), 3), "max", np.round(np.max(f1, 0), 3),
              "sd", np.round(np.std(f1, 0), 3), "disjoint", np.round(parts, 3).tolist())
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
