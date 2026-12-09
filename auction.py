"""20개 물건을 순서대로 파는 1가격 경매. 화폐 단위는 정산 시 원, reward는 기준월 만 원."""
import csv
from bisect import bisect_right
from dataclasses import dataclass
from itertools import permutations
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROUNDS, PERMITS, BUDGET = 20, 3, 5_800_000
GAMMA = 1.0  # 기본 학습 및 모든 정책의 평가: 한 판의 총실질이익
PASS, LOW, HIGH = range(3)
ACTION_NAMES = ("불참", "낮게", "높게")
RANK_ORDERS = tuple(permutations(range(4)))
STATE_SHAPE = (4, 4, 3, 5, 3)  # 회차 구간, 자사 입찰권, 예산 구간, 마진 구간, 상대 입찰권 구간
FINE_MARGINS = (10, 25, 37.5, 50, 65, 80, 95, 110, 130)
MARGIN_CUTS = (25, 50, 80, 110)


@dataclass(frozen=True)
class MarketConfig:
    budget: int = BUDGET
    permits: int = PERMITS
    fee_percent: int = 2
    bonus_multiplier: float = 1.
    shocks: tuple = (.88, 1., 1.12)
    rival_threshold_multiplier: float = 1.
    bid_percentages: tuple = (104, 118)

    def __post_init__(self):
        if (len(self.bid_percentages) != 2 or any(type(x) is not int for x in self.bid_percentages)
                or not 100 <= self.bid_percentages[0] < self.bid_percentages[1]):
            raise ValueError("낮은 호가와 높은 호가는 최저가의 100% 이상인 서로 다른 정수여야 합니다.")
        if not all(isinstance(x, int) and x >= 0 for x in (self.budget, self.fee_percent, self.permits)):
            raise ValueError("예산·수수료율·입찰권은 음이 아닌 정수여야 합니다.")
        if self.permits < 1 or not self.shocks or any(x <= 0 or not isfinite(x) for x in self.shocks):
            raise ValueError("양의 입찰권과 양의 매출 배수가 필요합니다.")
        if any(x < 0 or not isfinite(x) for x in (self.bonus_multiplier, self.rival_threshold_multiplier)):
            raise ValueError("가산금 및 경쟁사 기준 배율을 확인하세요.")


def read_csv(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def rival_rule(firm, low_margin, high_margin, t, scale=1.):
    """마진은 기준월 만 원. 세 회사 모두 학습 중 같은 규칙을 유지한다."""
    if firm == 1:  # 보수형
        return LOW if low_margin >= 34 * scale else PASS
    if firm == 2:  # 선별형. 초반에는 높은 마진을 기다리고 후반에 기준을 낮춘다.
        gate = (79 - 2 * t) * scale
        if high_margin >= gate:
            return HIGH
        return LOW if low_margin >= gate else PASS
    if high_margin >= 30 * scale:  # 공격형
        return HIGH
    return LOW if low_margin >= 23 * scale else PASS


@dataclass
class Lot:
    item: int
    name: str
    prices: tuple
    costs: tuple
    resale: tuple
    bonus: int
    low_margin: tuple
    cap: tuple
    margin_band: tuple
    rivals: tuple


def price_lot(item, row, t, factor, config=MarketConfig()):
    reserve = round(int(row["reserve_krw"]) * factor)
    handling = round(int(row["handling_krw"]) * factor)
    bonus = round(int(row["early_bonus_krw"]) * factor * config.bonus_multiplier * (19 - t) / 19)
    # 최저가의 104% 또는 118%를 1,000원 단위로 올림.
    prices = (0,) + tuple(((reserve * p + 99_999) // 100_000) * 1000 for p in config.bid_percentages)
    costs = (0,) + tuple(b + (b * config.fee_percent + 99) // 100 + handling for b in prices[1:])
    resale = tuple(round(int(row["resale_krw"]) * factor * quality) for quality in (.88, 1., 1.12))
    low = tuple((v + bonus - costs[LOW]) / (10_000 * factor) for v in resale)
    high = tuple((v + bonus - costs[HIGH]) / (10_000 * factor) for v in resale)
    cap = tuple(HIGH if h > 0 else LOW if l > 0 else PASS for l, h in zip(low, high))
    rivals = tuple(tuple(rival_rule(firm, l, h, t, config.rival_threshold_multiplier)
                         for l, h in zip(low, high)) for firm in (1, 2, 3))
    bands = tuple(bisect_right(MARGIN_CUTS, x) for x in low)
    return Lot(item, row["name"], prices, costs, resale, bonus, low, cap, bands, rivals)


class Market:
    def __init__(self, config=MarketConfig(), state_kind="base"):
        self.config = config
        self.state_kind = state_kind
        rights = config.permits + 1
        shapes = {"base": (4,rights,3,5,3), "margin_pair": (5,5), "no_time": (rights,3,5,3), "no_rivals": (4,rights,3,5),
                  "no_cash": (4,rights,5,3), "fine_margin": (4,rights,3,10,3)}
        if state_kind not in shapes:
            raise ValueError(f"정의되지 않은 상태 표현: {state_kind}")
        self.state_shape = shapes[state_kind]
        self.catalog = read_csv("catalog.csv")
        self.cpi = {r["month"]: float(r["index_2020_100"]) for r in read_csv("cpi_kr.csv")}
        if len(self.catalog) != ROUNDS or len({r["id"] for r in self.catalog}) != ROUNDS:
            raise ValueError("고유한 물건 20개가 필요합니다.")
        self.factors = {m: x / self.cpi["2024-12"] for m, x in self.cpi.items()}
        # 학습 반복에서 같은 가격 계산을 되풀이하지 않도록 공개 조건별 견적을 미리 만든다.
        self.lots = {m: [[price_lot(i, r, t, factor, config) for i, r in enumerate(self.catalog)]
                         for t in range(ROUNDS)] for m, factor in self.factors.items()}


class Episode:
    def __init__(self, market, months, rng):
        self.market = market
        self.returns = [0.] * 4   # 직전까지 정산된 회사별 실질이익 (평가 시 각 회차의 가중치는 1)
        self.best_rival = 0.
        self.month = rng.choice(months)
        self.factor = market.factors[self.month]
        order = rng.sample(range(ROUNDS), ROUNDS)
        self.lots = [market.lots[self.month][t][i] for t, i in enumerate(order)]
        self.grades = rng.choices(range(3), k=4 * ROUNDS)
        self.shocks = rng.choices(market.config.shocks, k=ROUNDS)
        self.priority = rng.choices(RANK_ORDERS, k=ROUNDS)
        self.tie = rng.choices(range(6), k=ROUNDS)  # 동률 Q값과 무작위 비교군용, 낙찰 추첨과 독립
        self.t = 0
        self.rights = [market.config.permits] * 4
        self.cash = [market.config.budget] * 4

    def _cap(self, lot, grade, company):
        if not self.rights[company] or self.cash[company] < lot.costs[LOW]:
            return PASS
        affordable = HIGH if self.cash[company] >= lot.costs[HIGH] else LOW
        return min(affordable, lot.cap[grade])

    def observe(self):
        t = self.t
        lot, grade = self.lots[t], self.grades[4 * t]
        rival_rights = sum(self.rights[1:])
        state = (t // 5, self.rights[0], bisect_right((2_000_000, 3_600_000), self.cash[0]),
                 lot.margin_band[grade], bisect_right((1, 4), rival_rights))
        kind = self.market.state_kind
        if kind == "margin_pair":
            revenue = lot.resale[grade] + lot.bonus
            margins = ((revenue - lot.costs[bid]) / (10_000 * self.factor) for bid in (LOW, HIGH))
            state = tuple(bisect_right(MARGIN_CUTS, margin) for margin in margins)
        elif kind == "no_time":
            state = state[1:]
        elif kind == "no_rivals":
            state = state[:-1]
        elif kind == "no_cash":
            state = state[:2] + state[3:]
        elif kind == "fine_margin":
            state = state[:3] + (bisect_right(FINE_MARGINS, lot.low_margin[grade]), state[-1])
        return state, self._cap(lot, grade, 0)

    def step(self, action):
        """자사 호가 선택 후에만 상대 호가와 매출 충격을 적용한다."""
        t, lot = self.t, self.lots[self.t]
        grades = self.grades[4*t:4*t+4]
        if not PASS <= action <= self._cap(lot, grades[0], 0):
            raise ValueError("입찰권·예산·예상 마진을 확인하세요.")
        actions = [action]
        for company in (1, 2, 3):
            grade = grades[company]
            proposed = lot.rivals[company - 1][grade]
            actions.append(min(proposed, self._cap(lot, grade, company)))
        best = max(actions)
        winner, nominal = -1, 0
        if best > PASS:
            winner = next(c for c in self.priority[t] if actions[c] == best)
            receipts = round(lot.resale[grades[winner]] * self.shocks[t]) + lot.bonus
            nominal = receipts - lot.costs[best]
            self.cash[winner] -= lot.costs[best]
            self.rights[winner] -= 1
            self.returns[winner] += nominal / (self.factor * 10_000)
            if winner > 0:
                self.best_rival = max(self.returns[1:])
        self.t += 1
        reward = nominal / (self.factor * 10_000) if winner == 0 else 0.
        return reward, winner, nominal
