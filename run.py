"""강화학습을 이용한 경매 입찰 전략 최적화

제한된 입찰권과 예산을 고려한 Q-learning 및 SARSA 비교
"""
import argparse
from datetime import datetime
from pathlib import Path
import random

import numpy as np

from auction import ACTION_NAMES, ROOT, Episode, Market
from experiment import FIRMS, LABELS, TEST_SEED, periods, play, run_study
from figures import save_figures
from matched import run_matched
from permit_study import read_json, run_permits
from sensitivity import run_sensitivity

def show(report):
    print("학습  {:,}판 × {}개 독립 시드    최종 평가  {:,}개 공통 경매".format(
        report["config"]["episodes"], report["config"]["seeds"], report["config"]["test"]))
    for name, values in report["scores"]["standard"].items():
        print(f'{LABELS[name]:<20} 총실질이익 {values["return"]:7.2f}만 원   '
              f'최고 경쟁사 대비 {values["gap"]:+7.2f}만 원   1위 {100*values["first"]:.1f}%')


def replay(source, example):
    r = read_json(source / "summary.json")
    if not 1 <= example <= r["config"]["test"]:
        raise ValueError(f'평가 예시 번호는 1부터 {r["config"]["test"]:,}까지입니다.')
    market = Market()
    with np.load(source/"q_tables.npz", allow_pickle=False) as tables:
        q = tables[f'q_0_{r["config"]["episodes"]}']  # 사전 지정한 첫 학습 시드
    env = Episode(market, periods(market)[2], random.Random(TEST_SEED + example - 1))
    print(f'평가 예시 {example}  ·  추첨된 경매 대상월 {env.month}')
    scores, trace = play(env, "q", q, detail=True)
    for x in trace:
        buyer = "유찰" if x["winner"] < 0 else FIRMS[x["winner"]]
        print(f'{x["round"]:02d}  {x["lot"]}  ·  {ACTION_NAMES[x["action"]]} {x["bid"]:,}원'
              f'  ·  {buyer}  ·  입찰권 {x["rights_before"]}→{x["rights_after"]}')
    print(f'자사 총실질이익 {scores[0]:.2f}만 원 / 최고 경쟁사 {scores[1]:.2f}만 원')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="빈 Q 표에서 시작해 제출용 실험을 재현")
    train.add_argument("--preset", choices=("full", "quick"), default="full")
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--out", type=Path)
    for name in ("show", "replay"):
        command = commands.add_parser(name)
        command.add_argument("--results", type=Path, default=ROOT / "results")
        if name == "replay":
            command.add_argument("--example", type=int, default=1)
    args = parser.parse_args()
    if args.command == "show":
        show(read_json(args.results / "base" / "summary.json"))
    elif args.command == "replay":
        replay(args.results / "base", args.example)
    else:
        if args.workers < 1:
            parser.error("--workers에는 양수를 입력하세요.")
        out = args.out or ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True, exist_ok=False)
        quick = args.preset == "quick"
        base = out / "base"
        summary = run_study(base, quick)
        run_sensitivity(base, out / "sensitivity", quick, args.workers)
        run_permits(base, out / "permits", args.workers)
        if not quick:
            run_matched(base, out / "information", args.workers)
        save_figures(out)
        show(summary)
        print("결과 폴더", out.resolve())


if __name__ == "__main__":
    main()
