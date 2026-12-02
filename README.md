# ITS privacy benchmark

Reproducible benchmark for the review *Privacy-Preserving Intelligent
Transportation Systems Using IoT and Wireless Sensor Networks*. It runs
published privacy schemes on the same SUMO mobility, the same adversaries
and the same metrics.

## Status

| Slot | Scheme | Source | State |
| --- | --- | --- | --- |
| Baseline | No protection | - | Done, tested |
| Central DP | Gaussian mechanism on (sum, count) | Dwork et al. 2006; Mironov 2017 | Done, tested |
| Secure aggregation | Pairwise masking, 4-round semi-honest | Bonawitz et al. 2017 | Done, tested |
| Lightweight WSN aggregation | SMART slice-mix-aggregate | He et al. 2007 | Done, tested |
| Local DP | to be chosen from screening | - | Open |
| FL with DP | Federated GRU + DP-SGD | Liu et al. 2020; Abadi et al. 2016 | Open (needs PyTorch) |
| Network | Veins/OMNeT++ packet loss and latency | Sommer et al. 2011, 2019 | Open |

Attacks: pseudonym linkage (external linker), membership inference on the
released aggregate, and input exposure to the aggregator and to an
eavesdropper. Accounting: Rényi DP per true vehicle and per pseudonym.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                                   # correctness checks

# 1. Build the scenario (needs SUMO and SUMO_HOME)
python scenario/build_scenario.py --osm scenario/area.osm.xml.gz --period 2.0 --end 3600 --seeds 10
python scenario/build_scenario.py --osm scenario/area.osm.xml.gz --period 3.0 --end 3600 --seeds 10

# 2. Run the benchmark and summarize (mean, 95% CI over seeds)
python -m itsbench.run --config configs/benchmark_p2.yaml --jobs 4
python -m itsbench.run --config configs/benchmark_p3.yaml --jobs 4
python -m itsbench.summarize results/<run-id>/rows.csv
```

`configs/smoke_synthetic.yaml` runs on toy grid mobility to check the code.
Its output goes to `results_test/` and is never reported.

## Design choices to report in the paper

* **Unit of report.** One value per vehicle per RSU per 60 s window: the
  vehicle's mean speed there. This fixes the DP sensitivity.
* **Pseudonyms** are applied after simulation (periodic change, random
  phase per vehicle, optional silent period), so one SUMO run serves every
  rotation setting. True vehicle ids are kept only for scoring.
* **Central DP** clips speeds to `vmax` and adds Gaussian noise to the
  sum and to w*count (w = vmax by default); L2 sensitivity
  sqrt(vmax^2 + w^2). Unweighted (w = 1) noise on the count made
  per-window means unusable in the smoke test. The mean estimate is
  clipped to [0, vmax] (post-processing). The aggregator is trusted;
  links are assumed AES-GCM encrypted.
* **Membership attack** uses the released count only. Its accuracy
  against central DP matches Phi(1 / (2 sigma_count)). A test that also
  uses the speed sum would be stronger.
* **Secure aggregation** uses real X25519, AES-CTR (PRG), AES-GCM and
  Shamir sharing over GF(2^521 - 1). Windows with fewer than
  `min_clients` vehicles are suppressed. The active-adversary consistency
  round is not implemented.
* **SMART** is adapted to a vehicular cell: neighbours are vehicles at the
  same RSU within radio range. Messages get link-layer retransmissions;
  a message lost after all retries makes the window fail, because slices
  are uniform mod 2^32.
* **Linkage attack** is a nearest-neighbour tracker with constant-velocity
  prediction and gating. It is a lower bound on what a stronger tracker
  could link.
* **Accounting** converts RDP to (epsilon, delta) with Mironov (2017),
  Prop. 3. `understatement_ratio` = true per-vehicle epsilon divided by the
  largest epsilon a per-pseudonym ledger shows for that vehicle.
* **CPU time** is measured in one process for all parties. Network
  transfer time comes from Veins, not from this code.

## Known limits

* Utility is currently measured on the aggregate (per-window mean speed).
  The downstream flow-prediction task arrives with the FL module.
* Packet loss is a parameter until the Veins coupling is added.
