"""경매 규칙, 시간 할인과 Q 갱신, 훈련 재현성에 대한 작은 회귀 테스트."""
import copy
from bisect import bisect_right
import random
import unittest

import numpy as np

from auction import BUDGET, GAMMA, HIGH, LOW, PASS, ROUNDS, STATE_SHAPE, Episode, Market
from auction import MarketConfig, price_lot, rival_rule
from experiment import FIELDS, action_for, interval, periods, play
from sensitivity import TAKE, describe
from permit_study import (COUNTS, PAIR_GRID, SINGLE_GRID, TEST_START, VALID_START, bank, gate_schedule,
                          margin_action, margins_for_path, quote_margins, restart, run_path, select_best, validate_rule)
from q_learning import greedy, train, update_q


class AuctionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = Market()

    def auction(self, seed=10):
        return Episode(self.market, ["2024-12"], random.Random(seed))

    def fixed_opening(self):
        env = self.auction()
        env.lots[0] = self.market.lots["2024-12"][0][0]  # 업무용 노트북
        env.grades[:4] = [1,1,1,1]
        env.shocks[0] = 1.
        return env

    def test_twenty_distinct_and_disjoint_dates(self):
        self.assertEqual(len({lot.item for lot in self.auction().lots}), ROUNDS)
        a,b,c = periods(self.market)
        self.assertEqual((len(a),len(b),len(c)), (11,4,8))
        self.assertLess(max(a),min(b))
        self.assertLess(max(b),min(c))

    def test_lost_bid_keeps_entire_budget_and_permit(self):
        env = self.fixed_opening()
        env.priority[0] = (3,2,1,0)
        reward, winner, _ = env.step(LOW)
        self.assertGreater(winner, 0)
        self.assertEqual((reward,env.rights[0],env.cash[0]), (0,3,BUDGET))

    def test_winner_pays_own_bid_fee_and_handling(self):
        env = self.fixed_opening()
        env.priority[0] = (0,1,2,3)
        reward, winner, nominal = env.step(HIGH)
        expected_cost = 1_947_000 + 38_940 + 165_000
        self.assertEqual((winner,env.rights[0],env.cash[0]), (0,2,BUDGET-expected_cost))
        self.assertEqual(nominal, 2_520_000 + 130_000 - expected_cost)
        self.assertAlmostEqual(reward,nominal/10_000)

    def test_no_bid_and_no_affordable_bid(self):
        env = self.fixed_opening()
        env.cash = [1,1,1,1]
        self.assertEqual(env.observe()[1], PASS)
        with self.assertRaises(ValueError):
            env.step(LOW)
        self.assertEqual(env.step(PASS), (0,-1,0))
        self.assertEqual(env.rights, [3]*4)

    def test_equal_high_bid_respects_draw(self):
        for priority, expected in [((0,1,2,3),0),((3,0,1,2),3)]:
            env = self.fixed_opening()
            env.priority[0] = priority
            self.assertEqual(env.step(HIGH)[1],expected)

    def test_bonus_changes_but_all_rounds_have_unit_weight(self):
        first,last=(self.market.lots["2024-12"][t][0] for t in (0,19))
        profit=lambda lot: lot.resale[1]+lot.bonus-lot.costs[LOW]
        self.assertEqual((profit(first),profit(last)),(734_680,604_680))
        self.assertEqual(GAMMA, 1.)
        self.assertEqual(GAMMA**19*profit(last),profit(last))
        env = self.auction()
        totals = np.zeros(4)
        for _ in range(ROUNDS):
            _, winner, amount = env.step(env.observe()[1])
            if winner >= 0:
                totals[winner] += amount / (env.factor * 10_000)
        np.testing.assert_allclose(env.returns, totals)

    def test_q_uses_valid_max_sarsa_uses_actual_action_and_terminal_uses_zero(self):
        s=(0,3,2,2,2)
        n=(0,2,1,1,2)
        q=np.zeros((*STATE_SHAPE,3))
        q[n] = [2.,7.,100.]
        update_q(q,s,1,3.,n,1,1.,.95)
        self.assertAlmostEqual(q[s][1],3+.95*7)
        update_q(q,s,1,3.,n,1,1.,.95,sarsa_action=0)
        self.assertAlmostEqual(q[s][1],3+.95*2)
        update_q(q,s,1,-2.,None,0,1.,.95)
        self.assertEqual(q[s][1],-2.)
        self.assertEqual(greedy(q[n],1,5),1)

    def test_training_changes_q_and_same_seed_reproduces_it(self):
        months = periods(self.market)[0]
        a,_ = train(self.market,months,0,40,{40})
        b,_ = train(self.market,months,0,40,{40})
        self.assertGreater(np.count_nonzero(a[40]),0)
        np.testing.assert_array_equal(a[40],b[40])
        self.assertTrue(np.all(a[0]==0))


    def test_all_firms_remain_within_resources(self):
        for seed in range(20):
            env=self.auction(seed)
            for _ in range(ROUNDS):
                _,cap=env.observe()
                before=env.rights.copy()
                _,winner,_=env.step(cap)
                for firm in range(4):
                    self.assertEqual(env.rights[firm],before[firm]-int(winner==firm))
                    self.assertGreaterEqual(env.cash[firm],0)
                    self.assertGreaterEqual(env.rights[firm],0)


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = Market()

    def episode(self, state="base", seed=5):
        market = copy.copy(self.market)
        market.state_kind = state
        return Episode(market, ["2024-12"], random.Random(seed))

    def test_observation_never_uses_future_grades_or_shocks(self):
        a, b = self.episode("base"), self.episode("base")
        b.grades[4:] = [2] * len(b.grades[4:])
        b.shocks[:] = [1.2] * ROUNDS
        self.assertEqual(a.observe(), b.observe())

    def test_two_margin_observation_hides_time_and_resources(self):
        standard = self.episode("base")
        coarse = self.episode("margin_pair")
        for step in range(ROUNDS):
            state, cap = standard.observe()
            bands, other_cap = coarse.observe()
            low, high = quote_margins(standard)
            self.assertEqual(bands, (bisect_right((25,50,80,110), low), bisect_right((25,50,80,110), high)))
            self.assertEqual((cap, state[3]), (other_cap, bands[0]))
            standard.step(PASS)
            coarse.step(PASS)
        self.assertEqual(Market(state_kind="margin_pair").state_shape, (5, 5))

    def test_budget_time_and_rival_boundaries(self):
        env = self.episode()
        for cash, band in ((1999999,0),(2000000,1),(3599999,1),(3600000,2)):
            env.cash[0] = cash
            self.assertEqual(env.observe()[0][2], band)
        for t in range(ROUNDS):
            env.t = t
            self.assertEqual(env.observe()[0][0], t//5)
        for rights, band in (((0,0,0),0),((0,0,1),1),((0,1,2),1),((0,1,3),2)):
            env.rights[1:] = rights
            self.assertEqual(env.observe()[0][-1], band)

    def test_config_changes_only_specified_price_components(self):
        row = self.market.catalog[0]
        base = price_lot(0,row,0,1.)
        alt = price_lot(0,row,0,1.,MarketConfig(fee_percent=0,bonus_multiplier=.5))
        self.assertEqual(base.prices,alt.prices)
        self.assertEqual(alt.bonus, round(base.bonus / 2))
        self.assertEqual(base.costs[HIGH]-alt.costs[HIGH], (base.prices[HIGH]*2+99)//100)
        market = Market(config=MarketConfig(permits=4,budget=0,shocks=(1.2,)))
        env = Episode(market,["2024-12"],random.Random(0))
        self.assertEqual(market.state_shape,(4,5,3,5,3))
        self.assertEqual((env.rights,env.cash,set(env.shocks)),([4]*4,[0]*4,{1.2}))
        metrics,_ = play(env,"rule",timing=True)
        self.assertEqual((metrics[FIELDS.index("wins")],metrics[-1]),(0,0))
        a = np.array(metrics)[TAKE].reshape(1,1,-1)
        self.assertIsNone(describe(a)["first_win_round"])
        self.assertEqual(describe(a)["no_win_rate"],1.)


    def test_rival_thresholds_and_inclusive_gates(self):
        self.assertEqual(rival_rule(1,34,50,0),LOW)
        self.assertEqual(rival_rule(2,41,40,19),LOW)
        self.assertEqual(rival_rule(2,41,41,19),HIGH)
        self.assertEqual(rival_rule(3,22.99,15,0),PASS)
        self.assertEqual(rival_rule(3,23,22,0),LOW)
        self.assertEqual(rival_rule(3,31,30,0),HIGH)

    def test_t_interval_and_seed_pairing(self):
        lo, hi = interval([1,2,3],True)
        self.assertAlmostEqual(hi,2+4.30265273/np.sqrt(3),places=6)
        self.assertAlmostEqual(lo+hi,4.)
        self.assertIsNone(interval([2.],True))
        self.assertEqual(interval([1.,1.],True),[1.,1.])


class PermitRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.markets = {k:Market(config=MarketConfig(permits=k)) for k in COUNTS}

    def test_margin_boundaries_priority_and_mask(self):
        self.assertEqual(margin_action(HIGH,(71,60),40,60),HIGH)
        self.assertEqual(margin_action(HIGH,(40,59.99),40,60),LOW)
        self.assertEqual(margin_action(HIGH,(39.99,35),40,60),PASS)
        self.assertEqual(margin_action(LOW,(71,65),40,60),LOW)
        self.assertEqual(margin_action(PASS,(71,65),40,60),PASS)

    def test_original_constant_and_new_constant_match(self):
        for k,market in self.markets.items():
            env = Episode(market,periods(market)[2],random.Random(TEST_START+7))
            for _ in range(ROUNDS):
                state,cap = env.observe()
                old = action_for("rule",None,50,env,state,cap)
                self.assertEqual(old,margin_action(cap,quote_margins(env),50,50))
                env.step(old)

    def test_validation_stop_and_full_settlement_match(self):
        market = self.markets[2]
        paths = bank(market,periods(market)[1],VALID_START,12)
        schedule = gate_schedule(20,40)
        quick = validate_rule(paths,[margins_for_path(e) for e in paths],schedule)
        ref = np.mean([run_path(e,schedule=schedule)[0] for e in paths])
        self.assertAlmostEqual(quick,ref)
        self.assertTrue(all(e.t==0 and e.rights==[2]*4 for e in paths))


    def test_grid_contains_old_benchmark_and_ties_are_repeatable(self):
        self.assertIn(50,SINGLE_GRID)
        self.assertTrue(all((g,g) in PAIR_GRID for g in SINGLE_GRID))
        self.assertEqual(len(PAIR_GRID),181)
        rows=[dict(family="split",a=a,b=b,validation_return=150.) for a,b in ((60,80),(60,60),(50,50))]
        self.assertEqual(select_best(rows,"split"),select_best(list(reversed(rows)),"split"))
        self.assertEqual(select_best(rows,"split")["a"],50)

    def test_quantities_share_paths_and_keep_losses_free(self):
        paths=[Episode(m,["2024-12"],random.Random(11)) for m in self.markets.values()]
        for env in paths:
            self.assertEqual(env.grades,paths[0].grades)
            self.assertEqual(env.priority,paths[0].priority)
            self.assertEqual([l.item for l in env.lots],[l.item for l in paths[0].lots])
        for k,env in zip(COUNTS,paths):
            self.assertEqual(env.rights,[k]*4)
            self.assertEqual(env.cash,[BUDGET]*4)
            env.priority[0]=(1,2,3,0)
            env.lots[0]=env.market.lots["2024-12"][0][0]
            env.grades[:4]=[1]*4
            _,winner,_=env.step(LOW)
            self.assertNotEqual(winner,0)
            self.assertEqual((env.rights[0],env.cash[0]),(k,BUDGET))

    def test_q_scores_match_original_evaluator_for_all_ticket_counts(self):
        for k,m in self.markets.items():
            env=Episode(m,periods(m)[2],random.Random(TEST_START+21))
            q=np.zeros((*m.state_shape,3))
            old,tr=play(restart(env),"q",q,detail=True,timing=True)
            new=run_path(env,q=q)
            np.testing.assert_allclose([new[i] for i in (0,1,2,3,4,5,8,9)],
                                       [old[i] for i in (0,2,3,6,7,5,8,12)])
            self.assertEqual(new[6],sum(r["action"]==LOW for r in tr))
            self.assertEqual(new[7],sum(r["action"]==HIGH for r in tr))
            self.assertLessEqual(new[3],k)


if __name__ == "__main__":
    unittest.main()
