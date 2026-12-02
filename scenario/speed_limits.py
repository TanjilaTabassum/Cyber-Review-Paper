"""Speed facts for choosing the DP clipping bound vmax.

vmax must be fixed from public information, not from the private reports
themselves, so the primary number is the highest legal lane speed in the
SUMO network (taken from OpenStreetMap). The observed speeds in the FCD
traces are printed only to report how often clipping actually bites.

    python scenario/speed_limits.py --net scenario/out/net.net.xml \
        --fcd scenario/out/fcd_p2_seed0.xml
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from itsbench.reports import load_fcd  # noqa: E402


def lane_speeds(net_path: str) -> np.ndarray:
    speeds = []
    for _, el in ET.iterparse(net_path, events=("end",)):
        if el.tag == "edge":
            if el.get("function") != "internal":
                speeds += [float(l.get("speed")) for l in el.findall("lane")]
            el.clear()
    return np.asarray(speeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--fcd", required=True)
    a = ap.parse_args()
    lim = lane_speeds(a.net)
    print(f"lanes: {len(lim)}")
    print(f"highest lane speed limit: {lim.max():.2f} m/s ({lim.max() * 3.6:.0f} km/h)")
    vals, counts = np.unique(np.round(lim, 2), return_counts=True)
    print("speed limits in the network (m/s: lanes):",
          ", ".join(f"{v:g}: {c}" for v, c in zip(vals, counts)))
    sp = load_fcd(a.fcd).speed.to_numpy()
    print(f"observed speeds: max {sp.max():.2f} m/s, 99.9th pct {np.percentile(sp, 99.9):.2f} m/s")
    for v in sorted({round(lim.max(), 2), round(1.2 * lim.max(), 2)}):
        print(f"share of samples above {v:g} m/s: {np.mean(sp > v):.4%}")


if __name__ == "__main__":
    main()
