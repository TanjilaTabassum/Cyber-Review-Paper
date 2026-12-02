"""Build the SUMO scenario and produce one FCD trace per seed.

Cross-platform (Windows, Linux, macOS). Needs SUMO installed and the
SUMO_HOME environment variable set (https://sumo.dlr.de/docs/Installing/).

    python scenario/build_scenario.py --osm scenario/area.osm.xml \
        --period 1.0 --end 3600 --seeds 10

Steps, all recorded in scenario/out/build_log.json for the paper:
  1. netconvert: OSM extract -> SUMO network
  2. randomTrips.py: fixed, seeded demand (one route file per seed)
  3. sumo: run each seed and write --fcd-output (positions in metres)

Get the OSM extract with SUMO's osmWebWizard.py, or export a bounding box
from https://www.openstreetmap.org/export. Record the area and the
download date in the paper; OSM data is ODbL-licensed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))


def tool(name: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    home = os.environ.get("SUMO_HOME")
    if home:
        for cand in (os.path.join(home, "bin", name), os.path.join(home, "bin", name + ".exe")):
            if os.path.exists(cand):
                return cand
    sys.exit(f"cannot find {name}; install SUMO and set SUMO_HOME")


def run(cmd: list[str], log: list) -> None:
    print("+", " ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, check=True)
    log.append({"cmd": cmd, "seconds": round(time.time() - t, 1)})


# A seed counts as free-flowing if teleports and vehicles still running at
# the end each stay under this share of inserted vehicles.
MAX_SHARE = 0.01


def read_stats(path: str, seed: int) -> dict:
    """Pick the scenario-quality numbers out of SUMO's --statistic-output."""
    root = ET.parse(path).getroot()
    veh = root.find("vehicles")
    tel = root.find("teleports")
    trip = root.find("vehicleTripStatistics")
    g = lambda el, k: float(el.get(k, 0)) if el is not None else 0.0
    ins = g(veh, "inserted")
    q = {"seed": seed, "inserted": int(ins), "running_at_end": int(g(veh, "running")),
         "teleports": int(g(tel, "total")), "mean_speed": round(g(trip, "speed"), 2),
         "mean_waiting_s": round(g(trip, "waitingTime"), 1)}
    q["ok"] = bool(ins) and q["teleports"] <= MAX_SHARE * ins and q["running_at_end"] <= MAX_SHARE * ins
    return q


def print_quality(quality: list) -> None:
    print("\nseed  inserted  running  teleports  speed  waiting  ok")
    for q in quality:
        print(f"{q['seed']:>4}  {q['inserted']:>8}  {q['running_at_end']:>7}  {q['teleports']:>9}"
              f"  {q['mean_speed']:>5}  {q['mean_waiting_s']:>7}  {'yes' if q['ok'] else 'NO'}")
    bad = [q["seed"] for q in quality if not q["ok"]]
    if bad:
        print(f"\nSeeds {bad} are congested (over {MAX_SHARE:.0%} teleports or still running). "
              "Use a larger --period.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm", required=True, help="OSM XML extract of the study area")
    ap.add_argument("--period", type=float, default=1.0,
                    help="randomTrips insertion period in s (lower = denser traffic)")
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--end", type=int, default=3600)
    ap.add_argument("--fringe-factor", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log: list = []
    home = os.environ.get("SUMO_HOME", "")
    rt = os.path.join(home, "tools", "randomTrips.py")
    if not os.path.exists(rt):
        sys.exit("randomTrips.py not found under $SUMO_HOME/tools")

    net = os.path.join(a.out, "net.net.xml")
    run([tool("netconvert"), "--osm-files", a.osm, "-o", net,
         "--geometry.remove", "--ramps.guess", "--junctions.join",
         "--tls.guess-signals", "--tls.discard-simple", "--tls.join",
         "--keep-edges.by-vclass", "passenger"], log)

    tag = f"p{a.period:g}"
    quality: list = []
    for s in range(a.seeds):
        routes = os.path.join(a.out, f"routes_{tag}_seed{s}.rou.xml")
        run([sys.executable, rt, "-n", net, "-r", routes,
             "-b", str(a.begin), "-e", str(a.end), "-p", str(a.period),
             "--fringe-factor", str(a.fringe_factor), "--seed", str(s),
             "--validate", "--vehicle-class", "passenger"], log)
        fcd = os.path.join(a.out, f"fcd_{tag}_seed{s}.xml")
        stats = os.path.join(a.out, f"stats_{tag}_seed{s}.xml")
        run([tool("sumo"), "-n", net, "-r", routes,
             "--begin", str(a.begin), "--end", str(a.end + 600),
             "--seed", str(s), "--step-length", "1",
             "--fcd-output", fcd, "--fcd-output.geo", "false",
             "--statistic-output", stats,
             "--no-step-log", "true", "--duration-log.statistics", "true"], log)
        quality.append(read_stats(stats, s))

    ver = subprocess.run([tool("sumo"), "--version"], capture_output=True, text=True).stdout
    with open(os.path.join(a.out, f"build_log_{tag}.json"), "w") as f:
        json.dump({"sumo_version": ver.splitlines()[0] if ver else "",
                   "args": vars(a), "quality": quality, "steps": log}, f, indent=2)
    print_quality(quality)
    print(f"\nTraces written to {a.out}. Point configs/benchmark.yaml at "
          f"fcd_{tag}_seed{{seed}}.xml")


if __name__ == "__main__":
    main()
