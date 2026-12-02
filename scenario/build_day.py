"""Time-varying "day" scenario, used only by the federated-learning part.

    python scenario/build_day.py --seeds 1

Reuses the benchmark network (scenario/out/net.net.xml). Each seed is one
day: demand changes hour by hour (randomTrips insertion period in s,
lower = denser). Positions are recorded every 5 s. The default profile is
a design choice, not a measured Dhaka demand curve.

Existing benchmark traces are not touched. Settings and per-day teleport
counts go to scenario/out/build_log_day.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))


def tool(name: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    home = os.environ.get("SUMO_HOME", "")
    for cand in (os.path.join(home, "bin", name), os.path.join(home, "bin", name + ".exe")):
        if os.path.exists(cand):
            return cand
    sys.exit(f"cannot find {name}; install SUMO and set SUMO_HOME")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=os.path.join(HERE, "out", "net.net.xml"))
    ap.add_argument("--periods", type=float, nargs="+", default=[6, 3, 2, 3, 6],
                    help="one insertion period per hour")
    ap.add_argument("--hour", type=int, default=3600, help="length of one segment in s")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--fringe-factor", type=float, default=10.0)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    if not os.path.exists(a.net):
        sys.exit(f"network not found: {a.net}")
    rt = os.path.join(os.environ.get("SUMO_HOME", ""), "tools", "randomTrips.py")
    if not os.path.exists(rt):
        sys.exit("randomTrips.py not found under $SUMO_HOME/tools")
    os.makedirs(a.out, exist_ok=True)
    end = a.hour * len(a.periods)
    days = []
    for s in range(a.seeds):
        routes = os.path.join(a.out, f"routes_day_seed{s}.rou.xml")
        trips = os.path.join(a.out, f"trips_day_seed{s}.trips.xml")
        fcd = os.path.join(a.out, f"fcd_day_seed{s}.xml")
        stats = os.path.join(a.out, f"stats_day_seed{s}.xml")
        subprocess.run([sys.executable, rt, "-n", a.net, "-o", trips, "-r", routes,
                        "-b", "0", "-e", str(end),
                        "-p", *[f"{p:g}" for p in a.periods],
                        "--fringe-factor", str(a.fringe_factor), "--seed", str(s),
                        "--validate", "--vehicle-class", "passenger"], check=True)
        subprocess.run([tool("sumo"), "-n", a.net, "-r", routes,
                        "--begin", "0", "--end", str(end + 600), "--seed", str(s),
                        "--step-length", "1", "--fcd-output", fcd,
                        "--fcd-output.geo", "false", "--device.fcd.period", "5",
                        "--statistic-output", stats, "--no-step-log", "true"], check=True)
        root = ET.parse(stats).getroot()
        day = {"seed": s,
               "vehicles": int(root.find("vehicles").get("inserted")),
               "teleports": int(root.find("teleports").get("total")),
               "fcd_mb": round(os.path.getsize(fcd) / 1e6, 1)}
        days.append(day)
        print(day, flush=True)
        with open(os.path.join(a.out, "build_log_day.json"), "w") as f:
            json.dump({"args": vars(a), "days": days}, f, indent=2)


if __name__ == "__main__":
    main()