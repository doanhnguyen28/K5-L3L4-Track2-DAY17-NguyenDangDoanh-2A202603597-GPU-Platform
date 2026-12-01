"""Builds submission/s3/design.yaml and DESIGN.md from the measured results.

    python submission/s3/_build/make_design.py

Every number that comes from a measurement is READ from results/s1.json and results/s2.json,
every derived number is COMPUTED with the formulas in DESIGN.md, so the design cannot drift
from the evidence. Assumptions (load, prices, derating) live in ASSUMPTIONS below - change one,
re-run, and the whole design (replicas, headroom, cost) follows.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
S3 = ROOT / "submission" / "s3"
RESULTS = ROOT / "results"

# ------------------------------------------------------------------ assumptions
ASSUMPTIONS = {
    # load: 100 hubs x 8 sorting lines x 2.5 parcels/s at the shift-start peak
    "hubs": 100, "lines_per_hub": 8, "parcels_per_line_s": 2.5,
    "peak_to_avg": 2.5,            # shift start vs 24 h average (two shifts, quiet nights)
    "slo_p95_ms": 200,             # conveyor diverter needs the label within ~0.25 s
    "peak_hours_per_day": 8,       # hours/day the fleet runs near peak
    # tiers
    "pre_rps_per_replica": 150,    # JPEG decode + crop, 2 vCPU pod (Pillow releases the GIL)
    "pre_latency_s": 0.02,
    "pre_cold_s": 5,
    "serve_batch": 16,             # small dynamic batch: at peak a 20 ms window only collects ~40 images
    "ha_floor": 2,                 # GPU replicas kept for availability (one per zone), not for capacity
    "gpu_latency_s": 0.08,         # batching window 20 ms + compute at batch 64
    "pod_overhead_cold_s": 30,     # node scale-up excluded; image pull + model load on a warm node
    "io_inflight": 64,             # async writer concurrency (S2: async overlaps IO waits)
    "io_latency_s": 0.06,          # same 60 ms remote call as S2 W3
    "io_cold_s": 3,
    "rho_cpu": 0.6, "rho_gpu": 0.6, "rho_io": 0.7,
    # prices (on-demand list prices, rounded)
    "gpu_hour_usd": 0.35,          # 1 x T4 attached to a VM
    "vcpu_hour_usd": 0.04,
    "spot_factor": 0.35,           # spot T4 ~ 35 % of on-demand
    "cpu_infer_vcpu": 4,           # CPU-only alternative: ResNet-18 64x64 on a 4 vCPU pod
    "cpu_infer_rps": 100,          # assumption, to verify with `s1 bench --dev` on a CPU node
}


def load_results():
    s1 = json.loads((RESULTS / "s1.json").read_text(encoding="utf-8"))
    s2 = json.loads((RESULTS / "s2.json").read_text(encoding="utf-8"))
    return s1, s2


def build():
    A = ASSUMPTIONS
    s1, s2 = load_results()
    X_gpu, T_cold = float(s1["X_gpu_img_s"]), float(s1["T_cold_s"])
    q = s2["autoscale_queue_sim"]; c = s2["autoscale_cpu_sim"]
    lam = A["hubs"] * A["lines_per_hub"] * A["parcels_per_line_s"]
    avg = lam / A["peak_to_avg"]

    def tier(name, kind, bound, X, rho, W, cold, signal, gpu, rmin):
        need = math.ceil(lam / (X * rho))
        return {"name": name, "kind": kind, "bound": bound, "load_share": 1.0,
                "per_replica_rps": round(X, 1), "target_util": rho, "replicas_peak": need,
                "replicas_min": min(rmin, need), "latency_s": W, "in_flight": round(lam * W, 1),
                "cold_start_s": round(cold, 1), "scale_signal": signal, "gpu": gpu}

    # X at a small serving batch: MEASURED in S1 (tag gpu_preproc, batch 16, fp32) - a conservative
    # lower bound, since the exported tag reaches X_gpu only at batch 512.
    small = json.loads((RESULTS / "s1" / "bench_gpu_preproc.json").read_text(encoding="utf-8"))["infer"]
    X_serve = float(small["img_s"])
    X_io = A["io_inflight"] / A["io_latency_s"]
    gpu_cold = T_cold + A["pod_overhead_cold_s"]
    tiers = [
        tier("preprocess", "Deployment", "cpu", A["pre_rps_per_replica"], A["rho_cpu"], A["pre_latency_s"],
             A["pre_cold_s"], "cpu", {"type": "none", "per_replica": 0, "sharing": "none"}, 4),
        tier("classifier", "Deployment", "gpu", X_serve, A["rho_gpu"], A["gpu_latency_s"],
             gpu_cold, "queue_depth", {"type": "nvidia-t4", "per_replica": 1, "sharing": "dedicated"}, 2),
        tier("result-writer", "Deployment", "io", X_io, A["rho_io"], A["io_latency_s"],
             A["io_cold_s"], "concurrency", {"type": "none", "per_replica": 0, "sharing": "none"}, 2),
    ]
    g = tiers[1]
    gpu_peak = max(g["replicas_peak"], A["ha_floor"])
    gpu_min = max(g["replicas_min"], A["ha_floor"])
    gh_min = gpu_min * 24
    gh_peak = gpu_peak * 24
    gh_real = gpu_peak * A["peak_hours_per_day"] + gpu_min * (24 - A["peak_hours_per_day"])
    cpu_pods_real = (tiers[0]["replicas_peak"] * A["peak_hours_per_day"]
                     + tiers[0]["replicas_min"] * (24 - A["peak_hours_per_day"]))
    usd_day = gh_real * A["gpu_hour_usd"] + cpu_pods_real * 2 * A["vcpu_hour_usd"]
    req_day = avg * 86400
    usd_1k = usd_day / req_day * 1000

    design = {
        "app": {"name": "LogiX-VN parcel classifier for 100 sorting hubs",
                "one_line": "Camera at each sorting line sends a parcel crop; ResNet-18 (S1) returns the class "
                            "that drives the diverter, for 800 lines instead of today's single test line."},
        "load": {"peak_rps": lam, "peak_to_avg": A["peak_to_avg"], "slo_p95_ms": A["slo_p95_ms"],
                 "assumption_why": f"{A['hubs']} hubs x {A['lines_per_hub']} lines x {A['parcels_per_line_s']} "
                                   "parcels/s at shift start (conveyor speed caps the rate per line); "
                                   "SLO from the diverter distance: label must arrive before the parcel "
                                   "reaches the gate."},
        "tiers": tiers,
        "evidence": {"from_s1": {"X_gpu_img_s": X_gpu, "T_cold_s": T_cold},
                     "from_s2": {"queue_policy_p95_wait_s": q["p95_wait_s"], "cpu_policy_p95_wait_s": c["p95_wait_s"]}},
        "cost": {"gpu_hour_usd": A["gpu_hour_usd"], "gpu_hours_per_day_min": gh_min,
                 "gpu_hours_per_day_peak": gh_peak, "usd_per_1k_requests": round(usd_1k, 5)},
        "failure_modes": [
            {"what": "Glare / dirty lens at one hub: images still arrive, predictions silently wrong",
             "detect": "per-hub mean max-softmax confidence drops > 15 % vs its 7-day baseline; share of "
                       "'low confidence' parcels per line",
             "respond": "route that line's parcels to the manual lane, page hub ops to clean the camera; "
                        "other hubs unaffected"},
            {"what": "Shift-start burst arrives faster than the 23-pod CPU preprocess tier can scale",
             "detect": "queue age p95 > 0.5 s and preprocess pods starting > 0 while the queue grows",
             "respond": "KEDA cron pre-scales preprocess to replicas_peak 10 min before each shift; queue keeps "
                        "parcels (no drop), diverter holds belt if label is late"},
            {"what": "New model version drifts numerically (fp16 / channels_last) or by data",
             "detect": "canary agreement vs fp32 reference < 98 % (same guard as S1 bench) on a shadow "
                       "sample; manual-audit disagreement rate",
             "respond": "automatic rollback of the canary Deployment; keep previous image pinned"},
            {"what": "Spot/preemptible GPU node reclaimed during peak",
             "detect": "ready classifier replicas < desired, node NotReady events",
             "respond": "PodDisruptionBudget minAvailable 2, one on-demand replica floor, KEDA re-adds "
                        "pods; queue absorbs the T_cold gap"},
        ],
    }
    numbers = {
        "lam": lam, "avg": avg, "X_gpu": X_gpu, "T_cold": T_cold, "s1_batch": s1.get("batch"),
        "s1_p95": s1.get("p95_ms"), "X_serve": round(X_serve, 1), "X_io": round(X_io, 1),
        "gpu_cold": round(gpu_cold, 1),
        "head_gpu": round(lam * gpu_cold), "head_pre": round(lam * A["pre_cold_s"]),
        "q_p95": q["p95_wait_s"], "c_p95": c["p95_wait_s"], "q_cost": round(q["cost"], 1),
        "c_cost": round(c["cost"], 1), "q_ws": round(q["worker_seconds"], 1), "c_ws": round(c["worker_seconds"], 1),
        "gh_min": gh_min, "gh_peak": gh_peak, "gh_real": gh_real, "usd_day": round(usd_day, 2),
        "req_day_m": round(req_day / 1e6, 1), "usd_1k": round(usd_1k, 5),
        "usd_1m": round(usd_1k * 1000, 2),
        **{f"{t['name'].replace('-', '_')}_{k}": t[k] for t in tiers
           for k in ("replicas_peak", "replicas_min", "in_flight", "per_replica_rps")},
        **A,
    }
    # trade-off: dedicated T4 replicas vs CPU-only inference pods (4 vCPU, X_cpu assumed)
    cpu_pod_usd_h = A["cpu_infer_vcpu"] * A["vcpu_hour_usd"]
    usd_per_img_cpu = cpu_pod_usd_h / (A["cpu_infer_rps"] * A["rho_cpu"] * 3600)
    numbers.update({
        "gpu_usd_1m_img": round(A["gpu_hour_usd"] / (X_serve * A["rho_gpu"] * 3600) * 1e6, 3),
        "cpu_usd_1m_img": round(usd_per_img_cpu * 1e6, 3),
        "breakeven_rps": round(A["gpu_hour_usd"] / 3600 / usd_per_img_cpu, 1),
        "cpu_pod_usd_h": round(cpu_pod_usd_h, 3),
        "spot_save_usd_day": round(24 * A["gpu_hour_usd"] * (1 - A["spot_factor"]), 2),
        "gpu_peak": gpu_peak, "gpu_min": gpu_min, "small_batch": small["batch"],
        "gpu_util_peak": round(lam / (gpu_peak * X_serve) * 100, 1),
        "gpu_util_exported": round(lam / (gpu_peak * X_gpu) * 100, 1),
        "pre_vcpu_peak": tiers[0]["replicas_peak"] * 2,
    })
    return design, numbers


def main():
    design, numbers = build()
    (S3 / "design.yaml").write_text(
        "# Generated by submission/s3/_build/make_design.py from results/s1.json + results/s2.json.\n"
        "# Edit ASSUMPTIONS in that script, not this file.\n"
        + yaml.safe_dump(design, sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")
    tpl = (Path(__file__).parent / "DESIGN_template.md").read_text(encoding="utf-8")
    (S3 / "DESIGN.md").write_text(tpl.format(**numbers), encoding="utf-8")
    print("wrote design.yaml and DESIGN.md")
    for t in design["tiers"]:
        print(f"  {t['name']:14s} X={t['per_replica_rps']:>8} rho={t['target_util']} -> replicas_peak={t['replicas_peak']}")


if __name__ == "__main__":
    main()
