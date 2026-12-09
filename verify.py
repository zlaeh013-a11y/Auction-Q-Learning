"""결과 파일에서 평균·신뢰구간을 재계산하고, 저장한 정책으로 경매를 다시 정산한다."""
import argparse
import csv
from itertools import product
from pathlib import Path
import random

import numpy as np
from scipy.stats import t

from auction import GAMMA, ROOT, ROUNDS, Episode, Market, MarketConfig
from experiment import periods, play
from matched import N, PAIRS, PROTOCOLS, STRIDE
from permit_study import read_json
from q_learning import greedy
from reproducibility import file_hash
from sensitivity import GROUPS, LEARNERS, TAKE, open_tables, table_name


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def same(actual, expected):
    if actual is None or expected is None:
        if actual is not expected:
            raise AssertionError("추정 불가 구간의 불일치")
        return
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=1e-10)


def ci(sample, by_seed):
    if len(sample)<2:
        return None
    center = np.mean(sample)
    cutoff = t.ppf(.975, len(sample)-1) if by_seed else 1.96
    width = cutoff * np.std(sample, ddof=1) / np.sqrt(len(sample))
    return [center-width, center+width]


def check_base(base):
    summary = read_json(base/"summary.json")
    assert summary["gamma_eval"] == summary["gamma_train"] == GAMMA == 1.0
    with np.load(base/"test_episodes.npz",allow_pickle=False) as raw:
        for market, scores in summary["scores"].items():
            for key, row in scores.items():
                sample = raw[market+"_"+key]
                same(sample.mean(axis=(0,1)),[row[k] for k in summary["fields"]])
                same(sample[:,:,0]-sample[:,:,1],sample[:,:,2])
                diff = raw[market+"_q"][:,:,0]-sample[:,:,0]
                effect = summary["paired"][market][key]
                same(diff.mean(),effect["delta"])
                same(ci(diff.mean(axis=1),True),effect["seed95"])
                same(ci(diff.mean(axis=0),False),effect["market95"])
        case = summary["case"]
        with np.load(base/"q_tables.npz",allow_pickle=False) as tables:
            m = Market()
            for n, field in ((case["early"],"early_return"),(case["late"],"late_return")):
                env = Episode(m,periods(m)[1],random.Random(case["seed"]))
                same(play(env,"q",tables[f"q_0_{n}"])[0][0],case[field])
        print(f"기본 시장·정책 {len(raw.files)}개 집계 및 대응 구간, 사례 재현 일치")
    curve = csv_rows(base/"learning_curve.csv")
    for point in summary["curve"]:
        values = [float(v["return_real"]) for v in curve if int(v["training_episodes"])==point["episodes"]]
        same(np.mean(values),point["mean"])
        same(ci(values,True),point["seed95"])


def check_extended(base, ext):
    summary = read_json(ext/"summary.json")
    protocol = read_json(ext/"protocol.json")
    n = summary["settings"]["episodes"]
    if protocol["matched_base_q_archive_sha256"] != file_hash(base/"q_tables.npz"):
        raise ValueError("추가 실험과 기본 Q표의 조합을 확인하세요.")
    with np.load(ext/"test_episodes.npz",allow_pickle=False) as archive:
        raw = {key: archive[key] for key in archive.files}
    for key, sample in raw.items():
        report = summary["scores"][key]
        same(sample[:,:,:6].mean(axis=(0,1)),[report[k] for k in summary["fields"][:6]])
        first = sample[:,:,-1]
        same((first==0).mean(),report["no_win_rate"])
        if np.any(first>0):
            same(np.mean(first[first>0]),report["first_win_round"])
        elif report["first_win_round"] is not None:
            raise ValueError("낙찰이 없는 경매 처리 오류")
    for name in GROUPS:
        for row in csv_rows(ext/(name+".csv")):
            reference = summary["scores"][row["policy"]]
            for metric in summary["fields"]:
                if reference[metric] is not None:
                    same(float(row[metric]),reference[metric])
    pairs = csv_rows(ext/"paired_differences.csv")
    for row in pairs:
        name, metric = row["comparison"], row["metric"]
        idx = summary["fields"].index(metric)
        left, right = name.split(" - ")
        diff = raw[left][:,:,idx] - raw[right][:,:,idx]
        same(diff.mean(), float(row["mean"]))
        same(ci(diff.mean(axis=1),True),[float(row["seed_low"]),float(row["seed_high"])] if row["seed_low"] else None)
        same(ci(diff.mean(axis=0),False),list(map(float,(row["market_low"],row["market_high"]))))
        same(summary["paired"][name][metric]["mean"],diff.mean())
    for key in raw:
        policy = key.split(".")[1]
        market = Market(state_kind=LEARNERS[policy].state)
        with open_tables(policy,base,ext/"models") as archive:
            table = archive[table_name(policy,0,n)]
        for i in (0, min(7,raw[key].shape[1]-1)):
            env = Episode(market,periods(market)[2],random.Random(summary["independent_test_start"]+i))
            metrics,_ = play(env,"q",table,timing=True)
            same(np.array(metrics)[TAKE],raw[key][0,i])
    print(f"추가 평가 정책·환경 {len(raw)}개, 대응 비교 {len(pairs)}개 지표 행, 경매 {2*len(raw)}개 재현 일치")


def check_permits(base, folder):
    from permit_study import (COUNTS, FAMILIES, POLICIES, SINGLE_GRID, PAIR_GRID, VALID_START, TEST_START,
                              bank, gate_schedule, load_q, restart, run_path)
    from experiment import settings

    data=read_json(folder/"summary.json")
    descriptor=read_json(folder/"protocol.json")
    choices=read_json(folder/"selection.json")
    assert data["settings"]==descriptor and data["selection"]==choices
    assert descriptor["base_q_sha256"]==file_hash(base/"q_tables.npz")
    cfg=settings(descriptor["episodes_per_seed"]==2000)
    assert descriptor["seeds"]==list(range(cfg.seeds))
    assert descriptor["test_start"]==TEST_START and descriptor["validation_start"]==VALID_START
    assert descriptor["validation_start"]+cfg.validation<=TEST_START
    grid=csv_rows(folder/"validation_grid.csv")
    raw_csv=csv_rows(folder/"policy_results.csv")
    pair_csv=csv_rows(folder/"paired_differences.csv")
    assert len(raw_csv)==len(COUNTS)*len(POLICIES)
    assert len(pair_csv)==len(data["paired"])==63
    assert len(grid)==len(COUNTS)*(len(SINGLE_GRID)+len(PAIR_GRID))
    policies={(row["permits"],row["policy"]):row for row in data["policies"]}
    with np.load(folder/"test_episodes.npz") as archives:
        raw={key:archives[key] for key in archives.files}
    for row in raw_csv:
        k,policy=int(row["permits"]),row["policy"]
        arr=raw[f"{k}_{policy}"]
        assert arr.shape==(cfg.seeds if policy in ("q","myopic") else 1,cfg.test,len(data["fields"]))
        for ix,metric in enumerate(data["fields"]):
            values=arr[:,:,ix]
            if metric=="first_win_round":
                values=values[values>0]
            target=float(values.mean()) if values.size else None
            same(target,float(row[metric]) if row[metric] else None)
            same(target,policies[k,policy][metric])
        same(arr[:,:,5],arr[:,:,6]+arr[:,:,7])
        assert (arr[:,:,3]<=k).all() and (arr[:,:,4]<=arr[:,:,3]).all() and (arr[:,:,8]<=580.000001).all()
        same((arr[:,:,-1]==0).mean(),float(row["no_win_rate"]))
        same(float(row["high_bid_share"]) if row["high_bid_share"] else None,
             arr[:,:,7].sum()/arr[:,:,5].sum() if arr[:,:,5].sum() else None)
    indexed={(r["permits"],r["left"],r["right"],r["metric"]):r for r in data["paired"]}
    for row in pair_csv:
        k=int(row["permits"])
        def resolve(name):
            return choices[str(k)]["primary_fixed"] if name=="primary_fixed" else name
        ix=data["fields"].index(row["metric"])
        a,b=[raw[f"{k}_{resolve(row[key])}"][:,:,ix] for key in ("left","right")]
        diff=a-b
        json_row=indexed[k,row["left"],row["right"],row["metric"]]
        same(diff.mean(),float(row["difference"]))
        same(diff.mean(),json_row["difference"])
        for axis,prefix in ((1,"seed"),(0,"path")):
            values=ci(diff.mean(axis=axis),by_seed=(axis==1))
            lo,hi=row[prefix+"_low"],row[prefix+"_high"]
            same(values,[float(lo),float(hi)] if lo else None)
            same(values,[json_row[prefix+"_low"],json_row[prefix+"_high"]] if lo else None)
    with np.load(base/"q_tables.npz") as existing,np.load(folder/"q_tables.npz") as new:
        for k in COUNTS:
            market=Market(config=MarketConfig(permits=k))
            months=periods(market)
            validation=bank(market,months[1],VALID_START,cfg.validation)
            selected=choices[str(k)]["families"]
            for fam in FAMILIES:
                candidates=[r for r in grid if r["family"]==fam and int(r["permits"])==k]
                expected={(g,g) for g in SINGLE_GRID} if fam=="single" else set(PAIR_GRID)
                assert {(int(r["a"]),int(r["b"])) for r in candidates}==expected
                best=min(candidates,key=lambda r:(-float(r["validation_return"]),abs(int(r["a"])-int(r["b"])),
                                                 abs(int(r["a"])-50)+abs(int(r["b"])-50),int(r["a"]),int(r["b"])))
                a,b=selected[fam]["a"],selected[fam]["b"]
                assert (a,b)==(int(best["a"]),int(best["b"]))
                schedule=gate_schedule(a,b)
                same(np.mean([run_path(env,schedule=schedule)[0] for env in validation]),float(best["validation_return"]))
                same(float(best["validation_return"]),selected[fam]["validation_return"])
            winner=max(("single","split"), key=lambda f:selected[f]["validation_return"])
            assert winner==choices[str(k)]["primary_fixed"]
            for pol in POLICIES:
                for i in (0,cfg.test//2,cfg.test-1):
                    env=Episode(market,months[2],random.Random(TEST_START+i))
                    q=None
                    if pol in ("q","myopic"):
                        q=load_q(k,pol,0,cfg,existing,new)
                        mode=pol
                        gate=0
                    elif pol=="split":
                        # 별도 재생: 허용된 각 호가를 직접 검사해 독립적으로 정산한다.
                        gates=(None,selected[pol]["a"],selected[pol]["b"])
                        history=[]
                        for step in range(ROUNDS):
                            state,cap=env.observe()
                            lot,grade=env.lots[step],env.grades[4*step]
                            permitted=[a for a in range(1,cap+1) if
                                       (lot.resale[grade]+lot.bonus-lot.costs[a])/(10000*env.factor)>=gates[a]]
                            a=max(permitted,default=0)
                            _,winner,_=env.step(a)
                            history.append((a,winner))
                        wins=[j+1 for j,(_,buyer) in enumerate(history) if buyer==0]
                        lo=sum(a==1 for a,_ in history)
                        hi=sum(a==2 for a,_ in history)
                        gap=env.returns[0]-max(env.returns[1:])
                        ref=[env.returns[0],gap,int(gap>0),len(wins),sum(j<=5 for j in wins),lo+hi,lo,hi,
                             (market.config.budget-env.cash[0])/10000,min(wins,default=0)]
                        same(ref,raw[f"{k}_{pol}"][0,i])
                        continue
                    else:
                        mode = "rule"
                        gate = descriptor["legacy_gate"] if pol == "legacy" else selected[pol]["a"]
                    v,tr=play(env,mode,q,gate,detail=True,timing=True)
                    ref=[v[0],v[2],v[3],v[6],v[7],v[5],sum(x["action"]==1 for x in tr),
                         sum(x["action"]==2 for x in tr),v[8],v[12]]
                    same(ref,raw[f"{k}_{pol}"][0,i])
    print(f"입찰권 실험 {len(raw_csv)}조합, 대응 차이·구간 {len(pair_csv)}행, 검증 후보 {len(grid):,}행 확인")
    print("선택한 6개 규칙의 전체 검증 이익과 최종 경매 표본 45건 재현 일치")


def check_information(base, root):
    for design, (kind, validation, start) in PROTOCOLS.items():
        folder = root / design
        protocol = read_json(folder / "protocol.json")
        assert protocol["test"] == start and protocol["validation"] == validation
        assert protocol["base_q_sha256"] == file_hash(base / "q_tables.npz")
        assert protocol["gamma"] == 1 and protocol["shared_feasibility_mask"]
        rows = csv_rows(folder / "validation.csv")
        assert {(int(r["low"]), int(r["high"])) for r in rows} == set(product(range(6), repeat=2))
        best = min(rows, key=lambda r: (-float(r["profit"]), abs(int(r["low"])-int(r["high"])),
                                        int(r["low"]), int(r["high"])))
        gate = read_json(folder / "selection.json")
        assert (int(best["low"]), int(best["high"])) == (gate["low"], gate["high"])
        market = Market(state_kind=kind)
        months = periods(market)[2]
        stats = csv_rows(folder / "seed_means.csv")
        assert len(stats) == 5
        for row in stats:
            seed = int(row["seed"])
            assert int(row["start"]) == start + STRIDE * seed
            filename = base / "q_tables.npz" if kind == "base" else folder / f"policies_{seed}.npz"
            with np.load(filename) as tables, np.load(folder / f"block_{seed}.npz") as block:
                for method in ("q","sarsa","rule"):
                    raw = block[method]
                    assert raw.shape == (N,)
                    same(raw.mean(), float(row[method]))
                    policy = None
                    if method != "rule":
                        key = f"{method}_{seed}_{protocol['episodes']}" if kind == "base" else method
                        policy = tables[key]
                    for index in (0, N // 2, N - 1):
                        env = Episode(market, months, random.Random(int(row["start"]) + index))
                        total = 0.
                        for step in range(ROUNDS):
                            state, cap = env.observe()
                            if method == "rule":
                                low, high = (state[3], state[3]) if kind == "base" else state
                                bid = 2 if cap == 2 and high >= gate["high"] else int(cap >= 1 and low >= gate["low"])
                            else:
                                bid = greedy(policy[state], cap, env.tie[step])
                            _, winner, nominal = env.step(bid)
                            if winner == 0:
                                total += nominal / (10_000 * env.factor)
                        same(total, raw[index])
        comparisons = csv_rows(folder / "comparisons.csv")
        pairs = PAIRS[design]
        assert len(comparisons) == len(pairs)
        for row in comparisons:
            a, b = row["comparison"].split(" minus ")
            assert (a, b) in pairs
            d = np.array([float(r[a])-float(r[b]) for r in stats])
            radius = t.ppf(1-.025/len(pairs), len(d)-1) * d.std(ddof=1) / np.sqrt(len(d))
            same([float(row[k]) for k in ("mean","low","high")], [d.mean(),d.mean()-radius,d.mean()+radius])
        print(f"동일 관측 {design} | 36개 후보, 동시 구간 3개, 독립 정산 45건 일치")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    root = parser.parse_args().results
    base = root / "base"
    for group in ("base", "sensitivity", "permits"):
        meta = read_json(root / group / "metadata.json")
        for name, digest in meta["sha256"].items():
            if file_hash(ROOT / name) != digest:
                raise ValueError(f"실행 때와 코드 또는 입력이 달라졌습니다: {name}")
    check_base(base)
    check_extended(base, root / "sensitivity")
    check_permits(base, root / "permits")
    if read_json(base / "metadata.json")["design"]["preset"] == "full":
        check_information(base, root / "information")
