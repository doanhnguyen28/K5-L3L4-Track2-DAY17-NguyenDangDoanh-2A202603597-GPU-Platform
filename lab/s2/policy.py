"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


HEADROOM = 1.5          # provision 50 % above the estimated arrival rate
BACKLOG_HORIZON = 0.3   # clear the current backlog within 0.3 x cold start
DOWN_WINDOW = 0.5       # keep the highest recent recommendation for 0.5 x cold start


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting, not on CPU.

    * arrival rate  lambda ~= tasks served now + growth of the queue per second
      (smoothed, and we take the max of raw/smoothed so a burst is not averaged away)
    * steady workers  = lambda * HEADROOM / capacity
    * backlog workers = waiting / (capacity * horizon): drain the queue within a time that
      scales with cold start (a slow-starting fleet must react harder, earlier)
    * the controller compares the target with ready + starting, so workers still in cold
      start are counted once - not ignored, not double counted
    * scale-down only to the max recommendation of the last DOWN_WINDOW * cold_s seconds,
      so a short dip does not make us pay the cold start again
    """
    prev = mem.get("prev_waiting", obs.waiting)
    mem["prev_waiting"] = obs.waiting
    lam = max(0.0, obs.running + (obs.waiting - prev) / DECIDE_EVERY)
    lam_smooth = 0.5 * mem.get("lam", lam) + 0.5 * lam
    mem["lam"] = lam_smooth
    lam_est = max(lam, lam_smooth)

    horizon = max(DECIDE_EVERY, BACKLOG_HORIZON * obs.cold_s)
    need = lam_est * HEADROOM / obs.capacity + obs.waiting / (obs.capacity * horizon)
    desired = math.ceil(need)

    window = DOWN_WINDOW * obs.cold_s
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    current = obs.ready + obs.starting
    if desired < current:
        desired = min(current, max(d for _, d in hist))
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
