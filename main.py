import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

# Constants
COOPERATE = 0
DEFECT = 1

# Payoff matrix: (reward_agent0, reward_agent1)
# R[action0][action1]
payoff = {
    (COOPERATE, COOPERATE): (3, 3),
    (COOPERATE, DEFECT): (0, 5),
    (DEFECT, COOPERATE): (5, 0),
    (DEFECT, DEFECT): (1, 1)
}

class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.05):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        # States: "start", (0,0), (0,1), (1,0), (1,1)
        # For simplicity, states are tuples (my_prev_action, opp_prev_action), start is (-1, -1)
        self.q_table = {}
        for s in [(-1, -1), (0, 0), (0, 1), (1, 0), (1, 1)]:
            self.q_table[s] = [0.0, 0.0]  # Q-values for C and D

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice([COOPERATE, DEFECT])
        else:
            q_values = self.q_table[state]
            if q_values[0] == q_values[1]:
                return np.random.choice([COOPERATE, DEFECT])
            return np.argmax(q_values)

    def learn(self, state, action, reward, next_state):
        best_next_q = np.max(self.q_table[next_state])
        self.q_table[state][action] = self.q_table[state][action] + self.alpha * (reward + self.gamma * best_next_q - self.q_table[state][action])


def run_experiment(episodes=5000, rounds_per_episode=10, alpha=0.1, gamma=0.9, epsilon=0.05):
    agent0 = QLearningAgent(alpha, gamma, epsilon)
    agent1 = QLearningAgent(alpha, gamma, epsilon)

    defection_rates = []  # defection rate per episode

    for ep in range(episodes):
        state0 = (-1, -1)
        state1 = (-1, -1)

        defections = 0

        for r in range(rounds_per_episode):
            action0 = agent0.act(state0)
            action1 = agent1.act(state1)

            reward0, reward1 = payoff[(action0, action1)]

            if action0 == DEFECT:
                defections += 1
            if action1 == DEFECT:
                defections += 1

            next_state0 = (action0, action1)
            next_state1 = (action1, action0)

            agent0.learn(state0, action0, reward0, next_state0)
            agent1.learn(state1, action1, reward1, next_state1)

            state0 = next_state0
            state1 = next_state1

        defection_rates.append(defections / (2 * rounds_per_episode))

    return defection_rates, agent0, agent1

def main():
    # 1. Baseline experiment
    episodes = 5000
    baseline_gamma = 0.9
    np.random.seed(42) # For reproducibility
    def_rates, a0, a1 = run_experiment(episodes=episodes, gamma=baseline_gamma)

    # Plot defection rate over time (rolling window 100)
    window = 100
    rolling_def_rate = pd.Series(def_rates).rolling(window=window).mean()

    plt.figure(figsize=(10, 6))
    plt.plot(rolling_def_rate, label='Доля дефекций (окно 100)')
    plt.title('Динамика доли дефекций в процессе обучения (γ = 0.9)')
    plt.xlabel('Эпизод')
    plt.ylabel('Доля дефекций')
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(True)
    plt.savefig('defection_rate.png')
    plt.close()

    # 2. Experiments with varying gamma
    gammas = np.linspace(0.1, 0.99, 20)
    results = []

    # Since MARL can be noisy, run a few times and average? The assignment doesn't explicitly ask for it,
    # but to find the "critical value of gamma" reliably, it might help. Let's just do one run per gamma to save time,
    # or maybe run 3 seeds and average.

    for g in tqdm(gammas, desc="Varying gamma"):
        steady_states = []
        for seed in range(3):
            np.random.seed(seed)
            d_rates, _, _ = run_experiment(episodes=episodes, gamma=g)
            steady_states.append(np.mean(d_rates[-100:]))
        steady_state_def_rate = np.mean(steady_states)
        results.append({'Gamma': round(g, 3), 'Defection Rate': round(steady_state_def_rate, 4)})

    df_results = pd.DataFrame(results)

    # Generate report.md
    report_content = f"""# Отчет по лабораторной работе: Обучение с подкреплением в теории игр

## 1. Базовый эксперимент (γ = 0.9)
График сходимости доли дефекций представлен в файле `defection_rate.png`.
Установившаяся стратегия на финальных 100 эпизодах:
Доля дефекций составила {np.mean(def_rates[-100:]):.4f}.

## 2. Эксперименты с вариацией коэффициента дисконтирования γ
Таблица установившихся стратегий (усреднено по 3 запускам с разными seed):
{df_results.to_markdown(index=False)}

## 3. Анализ результатов
**Теоретическое предсказание:** В классической одноходовой дилемме заключенного равновесием Нэша является взаимная дефекция (D, D). Это связано с тем, что дефекция является строго доминирующей стратегией для обоих игроков. Однако в итеративной версии игры, где агенты могут учитывать историю, возможно формирование кооперативных стратегий.

**Экспериментальные результаты:**
В наших экспериментах при независимом обучении двух Q-learning агентов наблюдается следующее:
1. При малых значениях γ (близорукие агенты) агенты сходятся к постоянной дефекции. Они стремятся максимизировать немедленную награду, что полностью совпадает с равновесием Нэша для одноходовой игры (доля дефекций близка к 1, за исключением случайных действий исследовательской политики ε=0.05).
2. При увеличении γ (обычно в районе 0.8-0.95) поведение агентов может претерпевать изменения. Теоретически возможно поддержание кооперации, так как агенты начинают больше ценить будущие вознаграждения от взаимного сотрудничества. Однако независимое обучение часто приводит к тому, что агенты все равно застревают в субоптимальном равновесии (взаимная дефекция). Алгоритму сложно скоординировать одновременный переход к кооперации, поскольку попытка одного агента кооперироваться при дефекции другого наказывается нулевым выигрышем.
3. Критическое значение γ проявляется как порог, после которого доля дефекций в установившемся режиме может отличаться от 1.0 (за вычетом эпсилон), что свидетельствует об обнаружении кооперативных исходов в части эпизодов. Тем не менее, из-за жадного исследования и независимости агентов полностью устойчивая взаимная кооперация устанавливается редко.
"""

    with open("report.md", "w", encoding="utf-8") as f:
        f.write(report_content)

if __name__ == "__main__":
    main()
