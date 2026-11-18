"""
evaluation/cost.py -- How expensive is each method to run?

The professor's list asks for inference/training cost, memory and latency.
These are measured separately from the long experiments, on a short run,
so timing code never slows down or disturbs the main results.

For each algorithm we play `steps` rounds (after a warm-up) and time every
call with time.perf_counter_ns():

  select_us_mean    average time to CHOOSE an action  (inference cost)
  update_us_mean    average time to LEARN from a reward (training cost)
  latency_p50_us,   median and 95th-percentile time of one decision
  latency_p95_us    (choose + learn): what a live system would feel
  rounds_per_sec    throughput
  n_params          number of learned numbers in the model
  state_kb          memory held by the model's arrays
  peak_kb           peak extra memory allocated during the timed run
                    (from Python's tracemalloc)

Timings depend on the computer; compare methods measured on the same
machine in the same session.
"""

import time
import tracemalloc

import numpy as np


def _state_bytes(obj, seen=None):
    """Total size of all numpy arrays reachable from an object."""
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    total = 0
    if isinstance(obj, (list, tuple)):
        for v in obj:
            total += _state_bytes(v, seen)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            if k.startswith("_") or k == "rng":      # skip caches and the RNG
                continue
            total += _state_bytes(v, seen)
    return total


def measure(algo, stream, steps=20_000, warmup=2_000):
    for t in range(warmup):
        x = stream.context(t)
        a = algo.select(x)
        algo.update(x, a, int(a == stream.correct_action(t)))
    sel = np.empty(steps)
    upd = np.empty(steps)
    tracemalloc.start()
    t0 = time.perf_counter()
    for i in range(steps):
        t = warmup + i
        x = stream.context(t)
        c0 = time.perf_counter_ns()
        a = algo.select(x)
        c1 = time.perf_counter_ns()
        algo.update(x, a, int(a == stream.correct_action(t)))
        c2 = time.perf_counter_ns()
        sel[i], upd[i] = c1 - c0, c2 - c1
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    lat = (sel + upd) / 1e3
    return dict(
        select_us_mean=sel.mean() / 1e3,
        update_us_mean=upd.mean() / 1e3,
        latency_p50_us=float(np.percentile(lat, 50)),
        latency_p95_us=float(np.percentile(lat, 95)),
        rounds_per_sec=steps / wall,
        n_params=int(algo.n_params()) if hasattr(algo, "n_params") else -1,
        state_kb=_state_bytes(algo) / 1024,
        peak_kb=peak / 1024,
    )
