"""Measure a known exposure step and the weaker copy of a displaced edge."""
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mars_isp as mars


def measure(edge):
    mars.set_num_threads(8)
    # Three views, 128 px overlap. The second view displaces the edge by four pixels.
    a = np.full((512, 512, 3), 80, np.uint8)
    a[:, edge:] = 160
    b = np.full_like(a, (100, 92, 96))
    b[:, edge+4-384:] *= 2
    c = np.full_like(a, (176, 184, 192))
    for curve in ("cosine", "twoband", "multiband"):
        for match in (False, True):
            times = []
            for _ in range(23):
                start = perf_counter_ns()
                out = mars.stitch.stitch_fixed([a, b, c], 384, curve=curve, gain_match=match,
                                               gain_mode="rgb", blend_width=8, low_band_width=32)
                times.append((perf_counter_ns()-start)/1e6)
            line = out[256].mean(axis=1)
            peaks = np.abs(np.diff(line))[[edge-1, edge+3]]
            print(curve, match, "end error", round(abs(line[-1]-160), 3),
                  "secondary/primary", round(min(peaks)/max(peaks), 3),
                  "ms/series", round(float(np.median(times[2:])), 3))


if __name__ == "__main__":
    for edge in (446, 438):
        print("edge", edge)
        measure(edge)
