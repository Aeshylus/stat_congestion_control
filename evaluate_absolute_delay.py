"""Test fixed physical delay thresholds using the frozen three-regime model."""
import json

import numpy as np
import torch

from arima_delay import get_delay, split_call_ids
from delay_data import calls
from delay_exceedance import ROOT
from evaluate_markov_increments import laplace_left, prediction_weights

THRESHOLDS = np.array([150., 200., 250., 300.])
HORIZONS = (1, 5, 10)
PER_CALL = 32
PATHS = 2048
SEED = 39817


def one_step(weights, previous, level, model):
    centers = previous[:, None] * model["slope"]
    zero = 1 - weights.sum(axis=1)
    probabilities = []
    for threshold in THRESHOLDS:
        gap = threshold - level
        tail = laplace_left((centers - gap[:, None]) / model["scale"])
        probabilities.append((weights * tail).sum(axis=1) + zero * (gap <= 0))
    return np.column_stack(probabilities)


def scores(p, y, current):
    persist = current[:, None] >= THRESHOLDS
    return np.stack((y.sum(0), p.sum(0), ((p-y)**2).sum(0), ((persist.astype(float)-y)**2).sum(0)))


@torch.inference_mode()
def simulate(model, upcoming_state, previous, levels, device):
    rg = torch.Generator(device=device).manual_seed(SEED)
    transition, p_zero, slope, scale = (torch.as_tensor(model[k], device=device, dtype=torch.float64)
                                        for k in ("transition", "p_zero", "slope", "scale"))
    trans_cdf = transition.cumsum(1)
    results = {h: [] for h in HORIZONS[1:]}
    thresholds = torch.as_tensor(THRESHOLDS, device=device)
    for start in range(0, len(levels), 128):
        stop = start+128
        start_cdf = torch.as_tensor(upcoming_state[start:stop], device=device).cumsum(1)
        shape = (len(start_cdf), PATHS)
        def uniform():
            return torch.rand(shape, generator=rg, device=device, dtype=torch.float64)
        u = uniform()
        state = (u >= start_cdf[:, :1]).long() + (u >= start_cdf[:, 1:2]).long()
        lag = torch.as_tensor(previous[start:stop, None], device=device)
        position = torch.as_tensor(levels[start:stop, None], device=device)
        peak = torch.full(shape, -torch.inf, device=device, dtype=torch.float64)
        for h in range(1, max(HORIZONS)+1):
            u = uniform()
            # Inverse Laplace CDF for a unit-scale innovation.
            z = torch.where(u < .5, torch.log(2*u.clamp_min(2.**-53)), -torch.log(2*(1-u)))
            lag = torch.where(uniform() < p_zero[state], 0., slope[state]*lag + scale[state]*z)
            position = position + lag
            peak = torch.maximum(peak, position)
            if h in results:
                prob = (peak[:,:,None] >= thresholds).sum(1).double()/PATHS
                results[h].append(prob.cpu().numpy())
            if h < max(HORIZONS):
                u = uniform()
                state = (u >= trans_cdf[state,0]).long() + (u >= trans_cdf[state,1]).long()
    return {h: np.concatenate(probs) for h, probs in results.items()}


def report(n, totals):
    return {"origins": n, **{key: (values/n).tolist() for key,values in
                             zip(("observed", "predicted", "brier", "persistence_brier"), totals)}}


def prepare_evaluation(model, cache, device):
    manifest, raw = calls(cache/"testbed")
    ids = split_call_ids(cache, "test")
    rng = np.random.default_rng(SEED)
    all_sum = np.zeros((4,len(THRESHOLDS)))
    n = 0
    sampled = []
    sample_calls = []
    has_previous = []
    for start in range(0,len(ids),96):
        delay = [200.+get_delay(manifest,raw,i) for i in ids[start:start+96]]
        lengths = np.array([len(d) for d in delay])
        current = np.zeros((lengths.max(),len(delay)))
        for i,d in enumerate(delay):
            current[:len(d),i] = d
        inc = np.diff(current,axis=0,prepend=current[:1])
        mask = np.arange(1,len(current))[:,None] < lengths[None,:]
        w = prediction_weights(model,inc.astype(np.float32),mask,device)
        level = current[:-1][mask]
        prev = inc[:-1][mask]
        p = one_step(w,prev,level,model)
        all_sum += scores(p,(current[1:][mask][:,None]>=THRESHOLDS).astype(float), level)
        n += len(w)
        # Map original (time,call) to the corresponding packed row.
        idx = np.zeros(mask.shape,dtype=np.int64)
        idx[mask] = np.arange(len(w))
        for i,d in enumerate(delay):
            origins = len(d)-max(HORIZONS)
            edges = np.linspace(0,origins,min(PER_CALL,origins)+1,dtype=int)
            t = rng.integers(edges[:-1],edges[1:])
            rows = idx[t,i]
            state = w[rows]/(1-model["p_zero"])
            state /= state.sum(axis=1,keepdims=True)
            obs = [d[t[:,None]+np.arange(1,h+1)].max(1) for h in HORIZONS]
            sampled.append(np.column_stack((level[rows],prev[rows],state,p[rows],*obs)))
            sample_calls.extend([start+i] * len(t))
            has_previous.extend(t > 0)
    return ids, n, all_sum, np.concatenate(sampled), np.array(sample_calls), np.array(has_previous)


def main():
    cache = ROOT / "cache"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    with np.load(ROOT / "models/short60/testbed-markov-risk-3.npz") as saved:
        model = {k: saved[k] for k in ("transition","p_zero","slope","scale","prior")}
    ids, n, all_sum, sample, _, _ = prepare_evaluation(model, cache, device)
    p_by_h = simulate(model,sample[:,2:5],sample[:,1],sample[:,0],device)
    p_by_h[1] = sample[:,5:5+len(THRESHOLDS)]
    out = {"event":"maximum of next K physical interval-mean delay values >= fixed threshold",
           "thresholds_ms":THRESHOLDS.tolist(),"test_calls":len(ids),"paths_per_sampled_origin":PATHS,
           "sample_per_call":PER_CALL,"seed":SEED,"one_step_all":report(n,all_sum),"sampled":{}}
    for j,h in enumerate(HORIZONS):
        y = sample[:,5+len(THRESHOLDS)+j,None] >= THRESHOLDS
        out["sampled"][str(h)] = report(len(sample),scores(p_by_h[h],y.astype(float),sample[:,0]))
        assert (np.diff(p_by_h[h], axis=1) <= 0).all()
        if h == 10:
            assert (p_by_h[10] >= p_by_h[5]).all()
    file = ROOT / "Esco/evaluation/absolute_thresholds.json"
    file.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
