"""Exercise the frozen three-regime feedback rule on the archived capacity profiles."""

from collections import deque
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "Esco" / "evaluation"
DT = 0.060
PROPAGATION = DT  # One reporting interval after the bottleneck.
THRESHOLD_MS = 200.
WARM_RATE = 1_200_000.
TARGETS = (None, .05, .10, .20)


class FluidFIFO:
    def __init__(self):
        self.cohorts = deque()
        self.backlog = 0.

    def advance(self, start, duration, rate, capacity):
        """Return departed bits and their bit-weighted time spent in the queue."""
        self.cohorts.append([start, rate * duration, rate])
        busy = min(duration, self.backlog / (capacity - rate)) if rate < capacity else duration
        served = capacity * busy + rate * (duration - busy)
        self.backlog = max(0., self.backlog + (rate - capacity) * duration)
        moment = 0.
        for departure, service, span in ((start, capacity, busy), (start + busy, rate, duration - busy)):
            remaining = service * span
            while remaining > 1e-7:
                if not self.cohorts:
                    if remaining > 1e-3:
                        raise ArithmeticError(f"Insufficient queued fluid ({remaining} bits)")
                    break
                cohort = self.cohorts[0]
                emitted, amount, arrival = cohort
                take = min(amount, remaining)
                mean_wait = (departure - emitted) + .5 * take * (1 / service - 1 / arrival)
                moment += take * max(0., mean_wait)
                remaining -= take
                departure += take / service
                if amount - take <= 1e-7:
                    self.cohorts.popleft()
                else:
                    cohort[0] += take / arrival
                    cohort[1] -= take
        return served, moment


class Predictor:
    def __init__(self, fitted):
        self.p = np.array(fitted["p_zero"])
        self.scale = np.array(fitted["scale"])
        self.slope = np.array(fitted["slope"])
        self.transition = np.array(fitted["transition"])
        self.w = np.array(fitted["prior"])
        self.delay = 1000 * PROPAGATION
        self.increment = 0.

    def observe(self, delay):
        current = delay - self.delay
        if current == 0:
            likelihood = self.p
        else:
            logl = np.log((1 - self.p) / (2 * self.scale)) - abs(current - self.slope * self.increment) / self.scale
            likelihood = np.exp(logl - logl.max())
        weights = (self.w @ self.transition) * likelihood
        self.w = weights / weights.sum()
        self.delay, self.increment = delay, current

    def risk(self):
        gap = THRESHOLD_MS - self.delay
        z = (gap - self.slope * self.increment) / self.scale
        half = .5 * np.exp(-abs(z))
        laplace_tail = np.where(z >= 0, half, 1 - half)
        return float((self.w @ self.transition) @ (self.p * (gap <= 0) + (1 - self.p) * laplace_tail))


def next_rate(rate, risk, target):
    if target is None:
        return WARM_RATE
    if risk > target:
        rate *= max(.65, 1 - (risk - target) / (2 * (1 - target)))
    elif risk < target / 2:
        rate += 40_000
    return min(5_000_000, max(50_000, rate))


def simulate(changes, target, fitted):
    times, capacities = np.array(changes).T
    queue = FluidFIFO()
    model = Predictor(fitted)
    for _ in range(int(70. / DT)):
        model.observe(1000 * PROPAGATION)
    rate = WARM_RATE
    pending_delay, pending_bits = 1000 * PROPAGATION, WARM_RATE * DT
    received = sent = total_delay = cases = 0.
    steps = round(180 / DT)
    for k in range(steps):
        start, end = 70. + k * DT, 70. + (k + 1) * DT
        rate = next_rate(rate, model.risk(), target)
        sent += rate * DT
        # The receiver now obtains the fluid discharged in the preceding tick.
        received += pending_bits
        total_delay += pending_delay
        cases += pending_delay >= THRESHOLD_MS
        model.observe(pending_delay)
        bits = wait = 0.
        index = np.searchsorted(times, start, side="right") - 1
        at = start
        while at < end:
            until = min(end, times[index + 1]) if index + 1 < len(times) else end
            delivered, weighted_wait = queue.advance(at, until - at, rate, capacities[index])
            bits += delivered
            wait += weighted_wait
            at = until
            index += 1
        pending_delay = round(1000 * (PROPAGATION + wait / bits), 3)
        pending_bits = bits
    # The pipeline contains the final tick and began with one warm-up tick.
    np.testing.assert_allclose(sent + WARM_RATE * DT, received + pending_bits + queue.backlog, rtol=1e-9)
    return {"realized_exceedance": cases / steps, "goodput_Mbps": received / (180 * 1e6),
            "mean_delay_ms": total_delay / steps, "intervals": steps}


def main():
    traces = json.loads((DATA / "fluid_capacity_traces.json").read_text())["traces"]
    source = json.loads((DATA / "markov_delay-3.json").read_text())
    fitted = source["candidates"][source["selected"]]
    runs = {}
    for target in TARGETS:
        key = "fixed_rate" if target is None else str(target)
        runs[key] = {name: simulate(trace["changes"], target, fitted) for name, trace in traces.items()}
    by_profile = {}
    for control, records in runs.items():
        by_profile[control] = {}
        for name in ("all", "slow", "medium", "fast"):
            data = [v for k, v in records.items() if name == "all" or f"_{name}-" in k]
            by_profile[control][name] = {k: float(np.mean([d[k] for d in data]))
                for k in ("realized_exceedance", "goodput_Mbps", "mean_delay_ms")}
    report = {"interval_s": DT, "evaluation_s": 180, "propagation_s": PROPAGATION,
              "threshold_ms": THRESHOLD_MS, "horizon_steps": 1, "targets": TARGETS[1:],
              "minimum_rate_bps": 50_000, "maximum_rate_bps": 5_000_000,
              "rate_increment_bps": 40_000, "fixed_rate_bps": WARM_RATE,
              "measurement_resolution_ms": .001, "summaries": by_profile, "runs": runs}
    (DATA / "markov_fluid_control.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, v in by_profile.items():
        print(name, v, flush=True)


if __name__ == "__main__":
    main()
