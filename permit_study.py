"""입찰권 2·3·4장 시장에서 검증으로 선택한 마진 규칙과 Q-learning을 비교한다."""
import copy
import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from auction import GAMMA, HIGH, LOW, PASS, ROUNDS, Episode, Market, MarketConfig
from experiment import interval, periods, settings, write_rows
from q_learning import greedy, train
from reproducibility import file_hash, record_run, started

COUNTS = (2, 3, 4)
VALID_START, TEST_START = 8_700_000, 9_700_000
SINGLE_GRID = tuple(range(0, 121, 5))
PAIR_GRID = tuple(sorted(set(product(range(0, 121, 10), repeat=2)) | {(g, g) for g in SINGLE_GRID}))
FAMILIES = ("single", "split")
POLICIES = ("q", "myopic", "legacy", *FAMILIES)
FIELDS = ("return", "gap", "first", "wins", "early_wins", "bids", "low_bids", "high_bids", "spent", "first_win_round")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quote_margins(env):
    t = env.t
    lot, grade = env.lots[t], env.grades[4*t]
    revenue = lot.resale[grade] + lot.bonus
    return tuple((revenue - lot.costs[a]) / (10_000 * env.factor) for a in (LOW, HIGH))


def margin_action(cap, margins, low_gate, high_gate):
    if cap >= HIGH and margins[1] >= high_gate:
        return HIGH
    if cap >= LOW and margins[0] >= low_gate:
        return LOW
    return PASS


def gate_schedule(low, high):
    return [(low, high)] * ROUNDS


def bank(market, months, start, size):
    return [Episode(market, months, random.Random(start+i)) for i in range(size)]


def restart(template):
    # 물건·등급·충격·동가 추첨만 공유하고 회사별 정산과 자원은 매번 새로 초기화한다.
    env = copy.copy(template)
    config = env.market.config
    env.t, env.best_rival = 0, 0.
    env.rights, env.cash, env.returns = [config.permits]*4, [config.budget]*4, [0.]*4
    return env


def validate_rule(paths, opportunities, schedule):
    total = 0.
    for template, margins in zip(paths, opportunities):
        env = restart(template)
        for t, lot in enumerate(env.lots):
            cap = env._cap(lot, env.grades[4*t], 0)
            env.step(margin_action(cap, margins[t], *schedule[t]))
            if env.rights[0] == 0:  # 검증 지표는 자사 이익이고 재투자는 없다.
                break
        total += env.returns[0]
    return total / len(paths)


def margins_for_path(template):
    env = restart(template)
    result = []
    for t in range(ROUNDS):
        env.t = t
        result.append(quote_margins(env))
    return result


def select_best(rows, family):
    # 검증 평균이 정확히 같으면 차이가 작은 기준쌍, 50에 가까운 기준, 낮은 수치 순.
    candidates = (r for r in rows if r["family"] == family)
    return min(candidates, key=lambda r:(-r["validation_return"],abs(r["a"]-r["b"]),
                                         abs(r["a"]-50)+abs(r["b"]-50),r["a"],r["b"]))


def select_rules(market, cfg):
    paths = bank(market, periods(market)[1], VALID_START, cfg.validation)
    margins = [margins_for_path(env) for env in paths]
    rows, shared = [], {}
    for fam in FAMILIES:
        pairs = [(x,x) for x in SINGLE_GRID] if fam=="single" else PAIR_GRID
        for a,b in pairs:
            if a==b and a in shared:
                value = shared[a]
            else:
                value = validate_rule(paths,margins,gate_schedule(a,b))
                if a==b:
                    shared[a] = value
            rows.append(dict(permits=market.config.permits,family=fam,a=a,b=b,validation_return=value))
    winners = {fam:select_best(rows,fam) for fam in FAMILIES}
    # 결론의 주 비교군은 고정 계열(단일·호가별)에서만 고른다. 동점이면 단순한 쪽.
    fixed = max(("single","split"),key=lambda f:winners[f]["validation_return"])
    return rows, {"families":winners,"primary_fixed":fixed}


def fit_one(k, cfg):
    market = Market(config=MarketConfig(permits=k))
    archive = {}
    for name,gamma in (("q",GAMMA),("myopic",0.)):
        for seed in range(cfg.seeds):
            tables,_ = train(market,periods(market)[0],seed,cfg.episodes,{cfg.episodes},gamma=gamma)
            archive[f"{k}_{name}_{seed}"] = tables[cfg.episodes]
    return archive


def calibrate_one(k, cfg):
    return select_rules(Market(config=MarketConfig(permits=k)),cfg)


def run_path(template, q=None, schedule=None):
    env = restart(template)
    n_low = n_high = early = first = 0
    for t in range(ROUNDS):
        state,cap = env.observe()
        if q is None:
            action = margin_action(cap,quote_margins(env),*schedule[t])
        else:
            action = greedy(q[state],cap,env.tie[t])
        n_low += action == LOW
        n_high += action == HIGH
        _,winner,_ = env.step(action)
        if winner == 0:
            early += t < 5
            if first == 0:
                first = t+1
    config = env.market.config
    profit, gap = env.returns[0], env.returns[0]-env.best_rival
    return (profit,gap,float(gap>0),config.permits-env.rights[0],early,n_low+n_high,n_low,n_high,
            (config.budget-env.cash[0])/10_000,first)


def load_q(k, policy, seed, cfg, base_q, added_q):
    return base_q[f"{policy}_{seed}_{cfg.episodes}"] if k==3 else added_q[f"{k}_{policy}_{seed}"]


def evaluate_one(k, base, out, cfg, choices, legacy):
    market = Market(config=MarketConfig(permits=k))
    paths = bank(market,periods(market)[2],TEST_START,cfg.test)
    raw = {}
    with np.load(base/"q_tables.npz") as base_q, np.load(out/"q_tables.npz") as added_q:
        for pol in ("q","myopic"):
            per_seed = []
            for seed in range(cfg.seeds):
                q = load_q(k,pol,seed,cfg,base_q,added_q)
                if q.shape != (*market.state_shape,3):
                    raise ValueError("입찰권 수와 Q표 차원이 일치하지 않습니다.")
                per_seed.append([run_path(env,q=q) for env in paths])
            raw[f"{k}_{pol}"] = np.array(per_seed)
    for pol in ("legacy",*FAMILIES):
        r = choices[str(k)]["families"].get(pol)
        schedule = gate_schedule(r["a"],r["b"]) if r else gate_schedule(legacy,legacy)
        raw[f"{k}_{pol}"] = np.array([[run_path(env,schedule=schedule) for env in paths]])
    return raw


def make_tables(raw, choices):
    scores, pairs = [], []
    for k in COUNTS:
        for pol in POLICIES:
            sample = raw[f"{k}_{pol}"]
            row = dict(permits=k,policy=pol)
            row.update(zip(FIELDS,sample.mean(axis=(0,1)).tolist()))
            times = sample[:,:,-1]
            row["first_win_round"] = float(times[times>0].mean()) if (times>0).any() else None
            row["no_win_rate"] = float((times==0).mean())
            row["high_bid_share"] = row["high_bids"]/row["bids"] if row["bids"] else None
            scores.append(row)
        fixed = choices[str(k)]["primary_fixed"]
        comparisons = [("q","primary_fixed"),("q","legacy"),("q","single"),("q","split"),
                       ("q","myopic"),("primary_fixed","legacy"),("split","single")]
        for left,right in comparisons:
            a = raw[f"{k}_{fixed if left=='primary_fixed' else left}"]
            b = raw[f"{k}_{fixed if right=='primary_fixed' else right}"]
            for i,metric in enumerate(FIELDS[:3]):
                diff = a[:,:,i]-b[:,:,i]
                seed_ci = interval(diff.mean(axis=1),True)
                path_ci = interval(diff.mean(axis=0))
                pairs.append(dict(permits=k,left=left,right=right,metric=metric,difference=float(diff.mean()),
                                  seed_low=seed_ci[0] if seed_ci else None,seed_high=seed_ci[1] if seed_ci else None,
                                  path_low=path_ci[0],path_high=path_ci[1]))
    return scores,pairs


def example(market, selection, legacy):
    env = Episode(market,["2024-12"],random.Random(0))
    env.lots[0] = market.lots["2024-12"][0][0]
    env.grades[0] = 1
    lot = env.lots[0]
    _, cap = env.observe()
    margins = quote_margins(env)
    actions = {"legacy":margin_action(cap,margins,legacy,legacy)}
    for k,r in selection["families"].items():
        actions[k] = margin_action(cap,margins,r["a"],r["b"])
    return dict(item=lot.name,grade=1.0,round=1,base_month="2024-12",estimated_resale=lot.resale[1],
                bonus=lot.bonus,prices=list(lot.prices[1:]),costs=list(lot.costs[1:]),margins=margins,
                actions=actions)


def run_permits(base, out, workers=3):
    base,out = Path(base),Path(out)
    baseline = read_json(base/"summary.json")
    if (baseline.get("gamma_train"), baseline.get("gamma_eval")) != (GAMMA, GAMMA):
        raise ValueError("현재 γ로 기본 실험을 먼저 실행하세요.")
    cfg = settings(baseline["config"]["episodes"]==2000)
    if baseline["config"]["episodes"]!=cfg.episodes or baseline["config"]["seeds"]!=cfg.seeds:
        raise ValueError("지원하는 기본 full 또는 quick 결과 폴더를 선택하세요.")
    if workers<1:
        raise ValueError("작업자 수는 1 이상이어야 합니다.")
    timer = started()
    out.mkdir(parents=True,exist_ok=False)
    legacy = baseline["gate"]
    design = dict(permits=COUNTS,budget=5_800_000,permits_apply_to="all_four_firms",legacy_gate=legacy,
                  single_grid=SINGLE_GRID,paired_grid=PAIR_GRID,periods=baseline["periods"],gamma_eval=GAMMA,
                  train_gamma={"q":GAMMA,"myopic":0.},alpha=.04,episodes_per_seed=cfg.episodes,
                  seeds=list(range(cfg.seeds)),validation_start=VALID_START,validation_count=cfg.validation,
                  test_start=TEST_START,test_count=cfg.test,market_rng_start=100_000,exploration_rng_start=200_000,
                  fitted_counts=[2,4],reused_count=3,seed_pairing="same exogenous auctions for every policy and permit count",
                  primary="Q minus the validation winner of single and split fixed gates; 3 permits primary, 2/4 sensitivity",
                  tie_break="larger validation mean; smaller |a-b|; closer to (50,50); smaller (a,b). Between fixed families: single first",
                  base_q_sha256=file_hash(base/"q_tables.npz"),workers=workers)
    write_json(out/"protocol.json",design)
    arch, choices, validation, raw = {}, {}, [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {k:pool.submit(fit_one,k,cfg) for k in (2,4)}
        fits = {k:pool.submit(calibrate_one,k,cfg) for k in COUNTS}
        for k,job in jobs.items():
            arch.update(job.result())
            print(f"{k}장 Q-learning 학습 완료",flush=True)
        np.savez_compressed(out/"q_tables.npz",**arch)
        for k,job in fits.items():
            rows,selected = job.result()
            validation.extend(rows)
            choices[str(k)] = selected
            print(f"{k}장 마진 검증 완료",flush=True)
        write_rows(out/"validation_grid.csv",validation)
        write_json(out/"selection.json",choices)
        for result in pool.map(partial(evaluate_one,base=base,out=out,cfg=cfg,choices=choices,legacy=legacy),COUNTS):
            raw.update(result)
    np.savez_compressed(out/"test_episodes.npz",**raw)
    scores,pairs = make_tables(raw,choices)
    write_rows(out/"policy_results.csv",scores)
    write_rows(out/"paired_differences.csv",pairs)
    report = dict(fields=FIELDS,settings=design,selection=choices,policies=scores,paired=pairs,
                  example=example(Market(),choices["3"],legacy))
    write_json(out/"summary.json",report)
    record_run(out,timer,design,["permit_study.py","auction.py","q_learning.py","experiment.py","reproducibility.py"])
    return report
