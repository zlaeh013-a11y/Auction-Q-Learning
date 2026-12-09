"""할인계수·학습률·상태만 바꿔 같은 평가 경매에서 비교한다."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial

import numpy as np

from auction import GAMMA, Market
from experiment import CONFIGS, CURVE_SEED, FIELDS, evaluate, interval, periods, settings, write_rows
from permit_study import read_json, write_json
from q_learning import train
from reproducibility import file_hash, record_run, started

NEW_TEST = 7_700_000
METRICS = ("return", "gap", "first", "early_wins", "wins", "bids", "first_win_round")
TAKE = [FIELDS.index(k) for k in METRICS[:-1]] + [len(FIELDS)]
ALPHAS = ("alpha01", "q", "alpha08", "alpha12")
GROUPS = {
    "gamma_sensitivity": ("myopic", "gamma50", "gamma80", "gamma95", "gamma99", "q"),
    "alpha_sensitivity": ALPHAS,
    "state_ablation": ("q", "no_time", "no_rivals", "no_cash", "fine_margin"),
}


@dataclass(frozen=True)
class Learner:
    alpha: float = .04
    gamma: float = GAMMA
    state: str = "base"


LEARNERS = {
    "q": Learner(), "myopic": Learner(gamma=0), "gamma50": Learner(gamma=.50),
    "gamma80": Learner(gamma=.80), "gamma95": Learner(gamma=.95), "gamma99": Learner(gamma=.99),
    "alpha01": Learner(alpha=.01), "alpha08": Learner(alpha=.08), "alpha12": Learner(alpha=.12),
    "no_time": Learner(state="no_time"), "no_cash": Learner(state="no_cash"),
    "no_rivals": Learner(state="no_rivals"), "fine_margin": Learner(state="fine_margin")
}


def train_one(key, cfg, models):
    spec = LEARNERS[key]
    market = Market(state_kind=spec.state)
    months = periods(market)[0]
    checkpoints = set(cfg.checkpoints) if key in ALPHAS else {cfg.episodes}
    result = {}
    for seed in range(cfg.seeds):
        visits = {}
        tables,_ = train(market, months, seed, cfg.episodes, checkpoints, alpha=spec.alpha, gamma=spec.gamma,
                         visit_snapshots=visits)
        for n, q in tables.items():
            if n in checkpoints:
                result[f"q_{seed}_{n}"] = q
        result[f"visits_{seed}"] = visits[cfg.episodes]
    target = models/(key+".npz")
    tmp = models/(key+".writing.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(target)
    return key


def open_tables(key, base, models, counts=False):
    if key in CONFIGS:
        return np.load(base/("visits.npz" if counts else "q_tables.npz"), allow_pickle=False)
    return np.load(models/(key+".npz"), allow_pickle=False)


def table_name(key, seed, n, counts=False):
    if key in CONFIGS:
        return f"{key}_{seed}_{n}"
    return f"visits_{seed}" if counts else f"q_{seed}_{n}"


def evaluate_one(key, base, models, cfg):
    market = Market(state_kind=LEARNERS[key].state)
    test = periods(market)[2]
    with open_tables(key, base, models) as tables:
        profit = [evaluate(market, test, NEW_TEST, cfg.test, "q", tables[table_name(key, seed, cfg.episodes)],
                           timing=True)[:, TAKE] for seed in range(cfg.seeds)]
    return "base." + key, np.stack(profit)


def describe(a):
    avg = a.mean(axis=(0,1))
    out = dict(zip(METRICS, avg.tolist()))
    times = a[:,:, -1]
    wins = times[times>0]
    out["first_win_round"] = float(wins.mean()) if wins.size else None
    out["no_win_rate"] = float(np.mean(times==0))
    for j,k in enumerate(METRICS[:2]):
        out[k+"_seed95"] = interval(a[:,:,j].mean(axis=1),True)
        out[k+"_market95"] = interval(a[:,:,j].mean(axis=0))
    return out


def contrast(diff):
    # 같은 학습 시드와 같은 경매끼리 먼저 차를 낸다. 동시 신뢰구간이 아니다.
    return {name:dict(mean=float(x.mean()), seed95=interval(x.mean(axis=1),True),
                      market95=interval(x.mean(axis=0))) for i,name in enumerate(METRICS[:4])
            for x in [diff[:,:,i]]}


def alpha_curve_one(key, base, models, cfg):
    market = Market()
    months = periods(market)[1]
    rows = []
    with open_tables(key,base,models) as tables:
        for n in cfg.checkpoints:
            for seed in range(cfg.seeds):
                q = tables[table_name(key,seed,n)]
                sample = evaluate(market,months,CURVE_SEED,cfg.curve,"q",q)[:,0]
                rows.append(dict(model=key,alpha=LEARNERS[key].alpha,episodes=n,seed=seed,
                                 mean_return=float(sample.mean())))
    return rows


def save_tables(output, cfg, raw):
    scores = {key: describe(values) for key, values in raw.items()}
    effects = {f"base.q - {key}": contrast(raw["base.q"] - values)
               for key, values in raw.items() if key != "base.q"}
    for name, models in GROUPS.items():
        rows = []
        for model in models:
            key = "base." + model
            row = {"policy": key}
            for metric, value in scores[key].items():
                if metric.endswith("95"):
                    row[metric + "_low"], row[metric + "_high"] = value or (None, None)
                else:
                    row[metric] = value
            rows.append(row)
        write_rows(output / (name + ".csv"), rows)
    rows = []
    for name, metrics in effects.items():
        for metric, estimate in metrics.items():
            low, high = estimate["seed95"] or (None, None)
            lo_path, hi_path = estimate["market95"]
            rows.append(dict(comparison=name, metric=metric, mean=estimate["mean"], seed_low=low,
                             seed_high=high, market_low=lo_path, market_high=hi_path))
    write_rows(output / "paired_differences.csv", rows)
    write_json(output / "summary.json", dict(settings=asdict(cfg), fields=METRICS, scores=scores,
              paired=effects, independent_test_start=NEW_TEST))


def run_sensitivity(base, output, quick, workers):
    cfg = settings(quick)
    ref = read_json(base / "summary.json")
    if ref["config"]["episodes"] != cfg.episodes or ref["gamma_eval"] != GAMMA:
        raise ValueError("기본 실험과 같은 학습량·평가 기준을 사용하세요.")
    output.mkdir(parents=True, exist_ok=False)
    models = output / "models"
    models.mkdir()
    timer = started()
    design = dict(settings=asdict(cfg), learners={k: asdict(spec) for k, spec in LEARNERS.items()},
                  seed_ids=list(range(cfg.seeds)), gamma_eval=GAMMA, independent_test_start=NEW_TEST,
                  curve_start=CURVE_SEED, matched_base_q_archive_sha256=file_hash(base / "q_tables.npz"))
    write_json(output / "protocol.json", design)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        new_models = [k for k in LEARNERS if k not in CONFIGS]
        for key in pool.map(partial(train_one, cfg=cfg, models=models), new_models):
            print("민감도 학습", key, flush=True)
        raw = dict(pool.map(partial(evaluate_one, base=base, models=models, cfg=cfg), LEARNERS))
        curves = list(pool.map(partial(alpha_curve_one, base=base, models=models, cfg=cfg), ALPHAS))
    np.savez_compressed(output / "test_episodes.npz", **raw)
    write_rows(output / "alpha_curve.csv", [row for curve in curves for row in curve])
    save_tables(output, cfg, raw)
    record_run(output, timer, design, ["sensitivity.py","auction.py","q_learning.py","experiment.py","reproducibility.py"])
