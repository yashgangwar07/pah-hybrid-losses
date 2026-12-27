"""How the band counts depend on the detection threshold, for single networks trained on W1 and TV.

Place this file in the folder transport/ of the repository.
usage: python threshold_check.py
"""
import os
import numpy as np
from scipy.signal import find_peaks
import core

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "transport")


def has_band(S, window, top, threshold):
    return np.array([len(find_peaks(S[n, window], prominence=max(threshold * top[n], 1e-6))[0]) > 0 for n in range(len(S))])


def main():
    data = core.Data("low")
    P = np.load(f"{RES}/pah_low_predictions.npz")
    nets = {"W1": P["M_emd_s0"], "TV": P["M_tv_s0"]}
    nets = {k: core.normalize(np.asarray(v, float)) for k, v in nets.items()}
    top = data.Yte.max(1)
    windows = [np.where((data.freq >= c - h) & (data.freq <= c + h))[0] for c, h, _ in core.BANDS.values()]
    print("share of bands found, and share of molecules without the band in which one is predicted; mean of five bands")
    for t in (0.02, 0.05, 0.10, 0.20, 0.30):
        out = []
        for name, S in nets.items():
            r = []
            for w in windows:
                true, found = has_band(data.Yte, w, top, t), has_band(S, w, top, t)
                r.append((found[true].mean(), found[~true].mean()))
            out.append("%s %.2f %.2f" % (name, *np.mean(r, 0)))
        print("%3.0f%%  " % (100 * t), "   ".join(out))


if __name__ == "__main__":
    main()
