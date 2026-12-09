"""실험 설계, 공통 경매 경로 평가, 정책별 결과 저장. run.py에서 호출한다."""
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from auction import GAMMA, PASS, ROUNDS, Episode, Market
from q_learning import greedy, train
from reproducibility import record_run, started

# 기본 설정은 결과를 보기 전에 고정한다. 평가용 seed는 학습·검증과 별도다.
CONFIGS = {"q": (.04, GAMMA, False), "sarsa": (.04, GAMMA, True),
           "myopic": (.04, 0., False), "alpha12": (.12, GAMMA, False)}
LABELS = {"q":"Q-learning", "sarsa":"SARSA", "myopic":"즉시 보상 Q (γ=0)",
          "alpha12":"Q-learning (α=0.12)",
          "rule":"고정 마진 규칙", "random":"무작위"}
FIRMS = ("우리 회사", "보수형", "선별형", "공격형")
CURVE_SEED, VAL_SEED, TEST_SEED = 3_100_000, 4_200_000, 5_300_000
TRAIN_LAST, VALID_LAST, TEST_LAST = "2025-10", "2026-02", "2026-10"
FIELDS = ("return", "best_rival", "gap", "first", "nominal", "bids", "wins", "early_wins",
          "spent", "rival_conservative", "rival_selective", "rival_aggressive")


def periods(market):
    months = sorted(market.cpi)
    return ([m for m in months if m <= TRAIN_LAST],
            [m for m in months if TRAIN_LAST < m <= VALID_LAST],
            [m for m in months if VALID_LAST < m <= TEST_LAST])


def write_rows(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(values, seed_axis=False):
    """학습 seed 평균에는 t 구간, 다수의 독립 경매 평균에는 정규근사 구간을 사용한다."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("독립 단위별로 평균을 낸 뒤 구간을 계산합니다.")
    if x.size < 2:
        return None
    center = x.mean()
    critical = student_t.ppf(.975, x.size - 1) if seed_axis else 1.96
    error = critical * x.std(ddof=1) / np.sqrt(x.size)
    return [float(center - error), float(center + error)]


def action_for(mode, table, gate, env, state, cap):
    t = env.t
    if mode == "random":
        return env.tie[t] % (cap + 1)
    if mode == "rule":
        if cap == PASS:
            return PASS
        lot, grade = env.lots[t], env.grades[4*t]
        for a in range(cap, PASS, -1):
            margin = (lot.resale[grade] + lot.bonus - lot.costs[a]) / (env.factor * 10_000)
            if margin >= gate:
                return a
        return PASS
    return greedy(table[state], cap, env.tie[t])


def play(env, mode, table=None, gate=0, detail=False, timing=False):
    if mode not in ("rule", "random") and (table is None or table.shape != (*env.market.state_shape, 3)):
        raise ValueError("Q표와 평가 상태의 차원이 일치해야 합니다.")
    totals = [0] * 4
    bids, early_wins, first_win, trace = 0, 0, 0, []
    for t in range(ROUNDS):
        state, cap = env.observe()
        rights_before = env.rights[0]
        a = action_for(mode, table, gate, env, state, cap)
        bids += a > PASS
        _, winner, nominal = env.step(a)
        early_wins += (winner == 0 and t < 5)
        if winner == 0 and first_win == 0:
            first_win = t + 1
        if winner >= 0:
            totals[winner] += nominal
        if detail:
            lot = env.lots[t]
            trace.append(dict(round=t+1, lot=lot.name, state=list(state), valid_cap=cap,
                              q_values=[] if table is None else table[state].tolist(), action=a, bid=lot.prices[a],
                              winner=winner, rights_before=rights_before, rights_after=env.rights[0], cash_after=env.cash[0],
                              profit=nominal if winner==0 else 0, return_so_far=env.returns[0]))
    returns, other = env.returns, env.best_rival
    config = env.market.config
    metrics = (returns[0], other, returns[0]-other, float(returns[0]>other),
               totals[0]/10_000, bids, config.permits-env.rights[0], early_wins,
               (config.budget-env.cash[0])/10_000, *returns[1:])
    if timing:
        metrics += (first_win,)  # 1~20. 낙찰이 없으면 0. 조건부 평균에서 제외한다.
    return metrics, trace


def evaluate(market, months, start, count, mode, table=None, gate=0, timing=False):
    rows = []
    for i in range(count):
        # 매 정책에 같은 공표월·물건 순서·등급·가격 충격·동가 추첨을 준다.
        env = Episode(market, months, random.Random(start+i))
        rows.append(play(env, mode, table, gate, timing=timing)[0])
    return np.array(rows)


@dataclass
class Settings:
    episodes: int
    seeds: int
    checkpoints: tuple
    validation: int
    curve: int
    test: int


def settings(quick):
    if quick:
        return Settings(2000, 2, (0, 100, 500, 1000, 2000), 180, 180, 300)
    return Settings(100_000, 5, (0, 100, 1000, 5000, 10_000, 25_000, 50_000, 75_000, 100_000),
                    2000, 2000, 6000)


def train_models(market, months, cfg, output):
    tables, counts, logs = {}, {}, []
    for mode, (alpha, gamma, sarsa) in CONFIGS.items():
        for seed in range(cfg.seeds):
            print(f"학습 {LABELS[mode]}  {seed+1}/{cfg.seeds}", flush=True)
            saves = set(cfg.checkpoints) if mode in ("q", "alpha12") else {cfg.episodes}
            visits = {}
            snapshot, events = train(market, months, seed, cfg.episodes, saves, alpha, gamma, sarsa,
                                     visit_snapshots=visits)
            for episode, q in snapshot.items():
                if mode in ("q", "alpha12") or episode == cfg.episodes:
                    tables[f"{mode}_{seed}_{episode}"] = q
            for episode, count in visits.items():
                counts[f"{mode}_{seed}_{episode}"] = count
            if mode == "q":
                logs.extend(events)
    np.savez_compressed(output/"q_tables.npz", **tables)
    np.savez_compressed(output/"visits.npz", **counts)
    write_rows(output/"training_examples.csv", logs)
    return tables, logs


def compare_market(market, months, cfg, tables, gate, scenario):
    runs, seed_rows = {}, []
    for mode in LABELS:
        sample = []
        for seed in range(cfg.seeds if mode in CONFIGS else 1):
            out = evaluate(market, months, TEST_SEED, cfg.test, mode,
                           tables.get(f"{mode}_{seed}_{cfg.episodes}"), gate)
            sample.append(out)
            seed_rows.append(dict(market=scenario, policy=mode, train_seed=seed if mode in CONFIGS else "",
                                  **dict(zip(FIELDS, out.mean(axis=0).tolist()))))
        runs[mode] = np.stack(sample)
    return runs, seed_rows


def summarize(runs):
    rows, paired = {}, {}
    primary = runs["q"]
    for mode, tensor in runs.items():
        episodes = tensor.mean(axis=0)
        seeds = tensor.mean(axis=1)
        mean = episodes.mean(axis=0)
        rows[mode] = dict(zip(FIELDS, mean.tolist()))
        rows[mode]["return_seed95"] = interval(seeds[:,0], True) if len(seeds)>1 else None
        rows[mode]["return_market95"] = interval(episodes[:,0])
        rows[mode]["gap_market95"] = interval(episodes[:,2])
        rows[mode]["first_market95"] = interval(episodes[:,3])
        delta = primary[:,:,0] - tensor[:,:,0]
        paired[mode] = dict(delta=float(delta.mean()), seed95=interval(delta.mean(axis=1), True),
                            market95=interval(delta.mean(axis=0)))
        gap_delta = primary[:, :, 2] - tensor[:, :, 2]
        paired[mode]["gap_delta"] = float(gap_delta.mean())
        paired[mode]["gap_seed95"] = interval(gap_delta.mean(axis=1), True)
        paired[mode]["gap_market95"] = interval(gap_delta.mean(axis=0))
    return rows, paired


def learning_curve(market, months, cfg, tables):
    detailed, summary = [], []
    for count in cfg.checkpoints:
        means = []
        for seed in range(cfg.seeds):
            out = evaluate(market, months, CURVE_SEED, cfg.curve, "q", tables[f"q_{seed}_{count}"])
            means.append(out[:,0].mean())
            detailed.append(dict(training_episodes=count, train_seed=seed, return_real=means[-1],
                                 mean_gap=out[:,2].mean(), first=out[:,3].mean()))
        summary.append(dict(episodes=count, mean=float(np.mean(means)), seed95=interval(means, True)))
    return detailed, summary


def learning_case(market, months, cfg, tables):
    """검증 경매에서 첫 번째 초기 입찰/후기 불참 사례. 최종 손익 부호는 선정에 사용하지 않는다."""
    early = 1000 if cfg.episodes > 2000 else 100
    before, after = (tables[f"q_0_{n}"] for n in (early,cfg.episodes))
    fallback = None
    for i in range(cfg.validation):
        seed = VAL_SEED + i
        paths = [play(Episode(market, months, random.Random(seed)), "q", q, detail=True) for q in (before, after)]
        differences = [t for t,(a,b) in enumerate(zip(paths[0][1],paths[1][1])) if a["action"] != b["action"]]
        if not differences:
            continue
        t = differences[0]
        case = dict(seed=seed, early=early, late=cfg.episodes, split_round=t+1,
                    month=Episode(market,months,random.Random(seed)).month,
                    early_trace=paths[0][1], late_trace=paths[1][1],
                    early_return=paths[0][0][0], late_return=paths[1][0][0])
        if fallback is None:
            fallback = case
        if paths[0][1][t]["winner"] == 0 and paths[1][1][t]["action"] == PASS:
            return case
    if fallback is None:
        raise RuntimeError("검증 경로에서 두 정책의 선택이 모두 같았습니다.")
    return fallback


def run_study(output, quick=False):
    timer = started()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cfg = settings(quick)
    normal = Market()
    training, _, _ = periods(normal)
    tables, _ = train_models(normal, training, cfg, output)
    report = evaluate_models(output, cfg, normal, tables)
    design = dict(preset="quick" if quick else "full", settings=asdict(cfg), markets=["standard"],
                  market_config=asdict(normal.config), state_kind="base", state_shape=normal.state_shape,
                  parameters={k:dict(alpha=a, gamma_train=g, sarsa=s)
                              for k,(a,g,s) in CONFIGS.items()},
                  gamma_eval=GAMMA, epsilon=[1.,.05,.70], seeds=list(range(cfg.seeds)),
                  market_rng="100000 + seed", behavior_rng="200000 + seed",
                  curve_start=CURVE_SEED, rule_validation_start=VAL_SEED, test_start=TEST_SEED,
                  periods=report["periods"], timing_scope="빈 Q표 학습, 평가, 원자료 저장. 그림 저장 시간 제외")
    record_run(output, timer, design, ["experiment.py","q_learning.py","auction.py","reproducibility.py"])
    return report


def evaluate_models(output, cfg, normal, tables):
    training, validation, test = periods(normal)
    choices = {}
    for gate in (0, 25, 50, 75, 100):
        a = evaluate(normal, validation, VAL_SEED, cfg.validation, "rule", gate=gate)
        choices[gate] = float(a[:,0].mean())
    gate = max(choices, key=choices.get)
    curve_raw, curve = learning_curve(normal, validation, cfg, tables)
    curve_rule = float(evaluate(normal, validation, CURVE_SEED, cfg.curve, "rule", gate=gate)[:,0].mean())
    curve_random = float(evaluate(normal, validation, CURVE_SEED, cfg.curve, "random")[:,0].mean())
    case = learning_case(normal, validation, cfg, tables)
    print(f"기본 평가 · {cfg.test:,}개 경매", flush=True)
    runs, seed_rows = compare_market(normal, test, cfg, tables, gate, "standard")
    estimates, contrasts = summarize(runs)
    scores, pairs = {"standard": estimates}, {"standard": contrasts}
    early = evaluate(normal, test, TEST_SEED, cfg.test, "q", tables[f"q_0_{case['early']}"])
    changes = runs["q"][0, :, 0] - early[:, 0]
    case["test_change"] = dict(mean=float(changes.mean()), improved=float((changes > 0).mean()),
                               tied=float((changes == 0).mean()), worse=float((changes < 0).mean()))
    archive = {"standard_" + mode: data for mode, data in runs.items()}
    np.savez_compressed(output/"test_episodes.npz", **archive)
    write_rows(output/"learning_curve.csv", curve_raw)
    write_rows(output/"seed_results.csv", seed_rows)
    report = dict(config=vars(cfg), gamma_train=CONFIGS["q"][1], gamma_eval=GAMMA, periods=dict(train=training,validation=validation,test=test), labels=LABELS,
                  fields=FIELDS, gate_validation=choices, gate=gate, curve=curve, curve_rule=curve_rule,
                  curve_random=curve_random, scores=scores, paired=pairs, case=case)
    (output/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report
