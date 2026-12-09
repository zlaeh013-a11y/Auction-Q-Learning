"""주 알고리즘은 Q-learning. SARSA 비교에서는 다음에 선택한 행동의 값을 사용한다."""
import random

import numpy as np

from auction import Episode, GAMMA, ROUNDS


def greedy(values, cap, tie):
    """허용된 행동만 비교한다. 같은 Q값은 해당 회차의 독립 난수로 고른다."""
    allowed = values[:cap + 1]
    top = max(allowed)
    winners = [a for a, v in enumerate(allowed) if v == top]
    return winners[tie % len(winners)]


def epsilon_at(episode, episodes):
    # 앞 70%에 걸쳐 1.0에서 0.05까지 선형으로 줄인다.
    return 1.0 - .95 * min((episode - 1) / max(1, .7 * episodes), 1.0)


def select_action(values, cap, tie, epsilon, rng):
    if rng.random() < epsilon:
        return rng.randrange(cap + 1), True
    return greedy(values, cap, tie), False


def update_q(q, state, action, reward, next_state, next_cap, alpha, gamma, sarsa_action=None):
    if next_state is None:
        next_value = 0.
    elif sarsa_action is None:
        next_value = max(q[next_state][:next_cap + 1])  # Q-learning: greedy target
    else:
        next_value = q[next_state][sarsa_action]         # SARSA: 행동 정책이 선택한 a'
    td_target = reward + gamma * next_value
    q[state][action] += alpha * (td_target - q[state][action])


def train(market, months, seed, episodes, checkpoints, alpha=.04, gamma=GAMMA, sarsa=False,
          visit_snapshots=None):
    if episodes < 1:
        raise ValueError("학습 판수는 양수여야 합니다.")
    market_rng = random.Random(100_000 + seed)
    behavior_rng = random.Random(200_000 + seed)
    q = np.zeros((*market.state_shape, 3), dtype=float)
    visits = np.zeros(q.shape, dtype=np.int64) if visit_snapshots is not None else None
    snapshots, trials = {0: q.copy()}, []
    for episode in range(1, episodes + 1):
        env = Episode(market, months, market_rng)
        epsilon = epsilon_at(episode, episodes)
        state, cap = env.observe()
        choice = select_action(q[state], cap, env.tie[0], epsilon, behavior_rng)
        while True:
            t = env.t
            action, exploring = choice
            if visits is not None:
                visits[state][action] += 1
            reward, winner, nominal = env.step(action)
            done = env.t == ROUNDS or env.rights[0] == 0
            next_state, next_cap = (None, 0) if done else env.observe()
            if sarsa and not done:
                choice = select_action(q[next_state], next_cap, env.tie[env.t], epsilon, behavior_rng)
            target_action = choice[0] if sarsa and not done else None
            update_q(q, state, action, reward, next_state, next_cap, alpha, gamma, target_action)
            if episode in checkpoints and seed == 0:
                trials.append(dict(episode=episode, round=t + 1, lot=env.lots[t].name, state=list(state),
                                   action=action, explored=exploring, winner=winner, reward=reward,
                                   nominal=nominal if winner == 0 else 0, rights_after=env.rights[0]))
            if done:
                break
            state, cap = next_state, next_cap
            if not sarsa:
                choice = select_action(q[state], cap, env.tie[env.t], epsilon, behavior_rng)
        if episode in checkpoints:
            snapshots[episode] = q.copy()
            if visit_snapshots is not None:
                visit_snapshots[episode] = visits.copy()
    return snapshots, trials
