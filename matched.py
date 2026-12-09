"""동일한 관측을 제공한 두 기존 실험. 마진 규칙을 검증에서 고르고 새 경매에서 비교한다."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import random

import numpy as np
from scipy.stats import t

from auction import Episode, GAMMA, Market, ROUNDS
from experiment import periods, settings, write_rows
from permit_study import margin_action, read_json, write_json
from q_learning import greedy, train
from reproducibility import file_hash

PROTOCOLS = {"basic": ("base", 18_000_000, 19_000_000),
             "two_margins": ("margin_pair", 16_000_000, 17_000_000)}
PAIRS = {"basic": (("q", "rule"), ("q", "sarsa"), ("sarsa", "rule")),
         "two_margins": (("q", "rule"), ("sarsa", "rule"), ("q", "sarsa"))}
N = 2_000
STRIDE = 10_000


def rule_action(state, cap, gates, state_kind):
    bands = (state[3], state[3]) if state_kind == "base" else state
    return margin_action(cap, bands, *gates)


def profits(market, months, start, method, gates=None, table=None):
    values = np.empty(N)
    for i in range(N):
        env = Episode(market, months, random.Random(start + i))
        for step in range(ROUNDS):
            state, cap = env.observe()
            if method == "rule":
                action = rule_action(state, cap, gates, market.state_kind)
            else:
                action = greedy(table[state], cap, env.tie[step])
            env.step(action)
        values[i] = env.returns[0]
    return values


def select_rule(market, start, out):
    months = periods(market)[1]
    rows = []
    for low, high in product(range(6), repeat=2):
        mean = profits(market, months, start, "rule", (low, high)).mean()
        rows.append(dict(low=low, high=high, profit=float(mean)))
    chosen = min(rows, key=lambda r: (-r["profit"], abs(r["low"]-r["high"]), r["low"], r["high"]))
    write_rows(out / "validation.csv", rows)
    write_json(out / "selection.json", chosen)
    return chosen["low"], chosen["high"]


def block(seed, design, base, out, gates, episodes):
    kind, _, start = PROTOCOLS[design]
    market = Market(state_kind=kind)
    training, _, test = periods(market)
    first = start + STRIDE * seed
    values = {}
    if kind == "base":
        with np.load(base / "q_tables.npz") as store:
            tables = {m: store[f"{m}_{seed}_{episodes}"] for m in ("q", "sarsa")}
    else:
        tables = {}
        for method in ("q", "sarsa"):
            history, _ = train(market, training, seed, episodes, {episodes}, sarsa=(method == "sarsa"))
            tables[method] = history[episodes]
        np.savez_compressed(out / f"policies_{seed}.npz", **tables)
    for method, table in tables.items():
        values[method] = profits(market, test, first, method, table=table)
    values["rule"] = profits(market, test, first, "rule", gates)
    np.savez_compressed(out / f"block_{seed}.npz", **values)
    return dict(seed=seed, start=first, **{m: float(v.mean()) for m, v in values.items()})


def run_matched(base, root, workers):
    config = settings(False)
    ref = read_json(base / "summary.json")
    if ref["config"]["episodes"] != config.episodes or ref["gamma_train"] != GAMMA:
        raise ValueError("동일 관측 비교에는 10만 판 기본 Q 표가 필요합니다.")
    root.mkdir(parents=True, exist_ok=False)
    for design, (kind, validation, test) in PROTOCOLS.items():
        out = root / design
        out.mkdir()
        pairs = PAIRS[design]
        write_json(out / "protocol.json", dict(state_kind=kind, gamma=GAMMA, alpha=.04,
                   episodes=config.episodes, seeds=list(range(config.seeds)), validation=validation,
                   test=test, validation_count=N, test_per_seed=N, stride=STRIDE, pairs=pairs,
                   base_q_sha256=file_hash(base / "q_tables.npz"), shared_feasibility_mask=True))
        gates = select_rule(Market(state_kind=kind), validation, out)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            job = partial(block, design=design, base=base, out=out, gates=gates, episodes=config.episodes)
            rows = list(pool.map(job, range(config.seeds)))
        write_rows(out / "seed_means.csv", rows)
        intervals = []
        for left, right in pairs:
            d = np.array([row[left] - row[right] for row in rows])
            mean = float(d.mean())
            radius = t.ppf(1 - .05 / (2 * len(pairs)), len(d)-1) * d.std(ddof=1) / np.sqrt(len(d))
            intervals.append(dict(comparison=left+" minus "+right, n_blocks=len(d),
                                  mean=mean, low=mean-radius, high=mean+radius))
        write_rows(out / "comparisons.csv", intervals)
        print("동일 관측 비교", design, flush=True)
