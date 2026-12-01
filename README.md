# WG-RL-01 Classic_Tabular

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol10 Ch01~05 · Environments: Bandit10, FrozenLake, FrozenLake8x8, Taxi

Bandits, dynamic programming, Monte Carlo, TD learning and Dyna (tabular).

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| C01 | Multi-armed Bandit (ε-greedy) | - → sample-average values + ε exploration | [Bandit10](Bandit10/C01_Epsilon_Greedy_Bandit.py) | Done | C_01 | V10 01_02 |
| C02 | UCB | C01 → upper-confidence-bound exploration | [Bandit10](Bandit10/C02_UCB_Bandit.py) | Done | C_01 | V10 01_04 |
| C03 | Gradient Bandit | C01 → softmax over preferences + reward baseline | [Bandit10](Bandit10/C03_Gradient_Bandit.py) | Done | C_01 | V10 01_03 |
| C04 | Brute-force Search | - → enumerate and evaluate deterministic action sequences | [FrozenLake](FrozenLake/C04_Brute_Force_Search.py) | Done | C_02, D(Tab)_01 | V10 01_06 |
| D01 | Policy Iteration | - → alternate policy evaluation and greedy improvement (model p) | [FrozenLake](FrozenLake/D01_Policy_Iteration.py)<br>[FrozenLake8x8](FrozenLake8x8/D01_Policy_Iteration.py) | Done | D_A0/A2/A4/A6 | V10 03_02 |
| D02 | Value Iteration | D01 → max backup instead of expectation | [FrozenLake](FrozenLake/D02_Value_Iteration.py)<br>[FrozenLake8x8](FrozenLake8x8/D02_Value_Iteration.py) | Done | D_A1/A3/A5/A7 | V10 03_03 |
| D03 | Monte Carlo Prediction | - → first-visit average of returns | [FrozenLake](FrozenLake/D03_MC_Prediction.py) | Done | D(Tab)_03 | V10 04_01 |
| D04 | TD(0) Prediction | D03 → one-step bootstrap | [FrozenLake](FrozenLake/D04_TD0_Prediction.py) | Done | D(Tab)_04 | V10 05_01 |
| D05 | Monte Carlo Control | D03 → average returns of (s, a) + ε-greedy improvement | [FrozenLake](FrozenLake/D05_MC_Control.py) | Done | D(Tab)_05 | V10 04_02 |
| D06 | SARSA | D04 → on-policy TD control | [FrozenLake](FrozenLake/D06_SARSA.py) | Done | D(Tab)_06.01/06.06 | V10 05_02 |
| D07 | Q-Learning (Q-Table) | D06 → off-policy max target | [FrozenLake](FrozenLake/D07_Q_Learning.py)<br>[FrozenLake8x8](FrozenLake8x8/D07_Q_Learning.py)<br>[Taxi](Taxi/D07_Q_Learning.py) | Done | D(Tab)_06.02/06.07/06.13, E-12 | V10 05_05 |
| D08 | Expected SARSA | D06 → expected value of the next action as the target | [FrozenLake](FrozenLake/D08_Expected_SARSA.py) | Done |  | V10 05_05 |
| D09 | SARSA(λ) | D06 → eligibility traces | [FrozenLake](FrozenLake/D09_SARSA_Lambda.py) | Done | D(Tab)_06.03/06.08 | V10 05_03 |
| D10 | n-step SARSA | D06 → n-step returns | [FrozenLake](FrozenLake/D10_n_step_SARSA.py) | Done | D(Tab)_06.04/06.09 | V10 05_04 |
| D11 | Dyna-Q | D07 → planning updates from a learned model | [FrozenLake](FrozenLake/D11_Dyna_Q.py) | Done | D(Tab)_06.05/06.10 | V10 05_07 |
| D12 | Dyna-Q+ | D11 → exploration bonus for long-untried (s, a) | [FrozenLake](FrozenLake/D12_Dyna_Q_Plus.py) | Done | D(Tab)_06.11 | V10 05_07 |
| D13 | Prioritized Sweeping | D11 → update predecessors of large changes first | [FrozenLake](FrozenLake/D13_Prioritized_Sweeping.py) | Done | D(Tab)_06.12 | V10 05_07 |
| C05 | Softmax / Boltzmann Exploration | C01 → softmax over value estimates | [Bandit10](Bandit10/C05_Softmax_Bandit.py) | Done |  | V10 01_03 |
| C06 | Thompson Sampling | C01 → act on a sample from the posterior | [Bandit10](Bandit10/C06_Thompson_Sampling.py) | Done |  | V10 01_05 |
| D15 | Iterative Policy Evaluation | - → repeated Bellman expectation backups | [FrozenLake](FrozenLake/D15_Iterative_Policy_Evaluation.py) | Done |  | V10 03_01 |
| D16 | n-step Q-Learning | D07 → n-step off-policy target (uncorrected) | [FrozenLake](FrozenLake/D16_n_step_Q_Learning.py) | Done |  | V10 05_06 |

21 of 21 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| Brute_Force_Search_FrozenLake | 5 | - | - | - | plan_length 6 |
| Dyna_Q_FrozenLake | 5 | 5/5 | 1047 | 0.992 | - |
| Dyna_Q_Plus_FrozenLake | 5 | 5/5 | 1098 | 0.978 | - |
| Epsilon_Greedy_Bandit_Bandit10 | 5 | - | - | - | final_avg_reward 1.363, final_pct_optimal 0.7919 |
| Expected_SARSA_FrozenLake | 5 | 5/5 | 1082 | 0.992 | - |
| Gradient_Bandit_Bandit10 | 5 | - | - | - | final_avg_reward 1.5, final_pct_optimal 0.8543 |
| Iterative_Policy_Evaluation_FrozenLake | 5 | - | - | - | V_start 0.004477 |
| MC_Control_FrozenLake | 5 | 5/5 | 1064 | 0.986 | - |
| MC_Prediction_FrozenLake | 5 | - | - | - | final_rmse 0.009999, V_start 0.004516 |
| Policy_Iteration_FrozenLake | 5 | - | - | - | greedy_success_rate 1, V_start 0.951 |
| Policy_Iteration_FrozenLake8x8 | 5 | - | - | - | greedy_success_rate 1, V_start 0.8775 |
| Prioritized_Sweeping_FrozenLake | 5 | 5/5 | 1060 | 0.990 | - |
| Q_Learning_FrozenLake | 5 | 5/5 | 1078 | 0.982 | - |
| Q_Learning_FrozenLake8x8 | 5 | 5/5 | 5877 | 0.986 | - |
| Q_Learning_Taxi | 5 | 3/5 | 2454 | 7.378 | - |
| SARSA_FrozenLake | 5 | 5/5 | 1089 | 0.990 | - |
| SARSA_Lambda_FrozenLake | 5 | 5/5 | 1111 | 0.994 | - |
| Softmax_Bandit_Bandit10 | 5 | - | - | - | final_avg_reward 1.437, final_pct_optimal 0.7357 |
| TD0_Prediction_FrozenLake | 5 | - | - | - | final_rmse 0.01337, V_start 0.003694 |
| Thompson_Sampling_Bandit10 | 5 | - | - | - | final_avg_reward 1.519, final_pct_optimal 0.9147 |
| UCB_Bandit_Bandit10 | 5 | - | - | - | final_avg_reward 1.486, final_pct_optimal 0.8535 |
| Value_Iteration_FrozenLake | 5 | - | - | - | greedy_success_rate 1, V_start 0.951 |
| Value_Iteration_FrozenLake8x8 | 5 | - | - | - | greedy_success_rate 1, V_start 0.8775 |
| n_step_Q_Learning_FrozenLake | 5 | 5/5 | 1093 | 0.992 | - |
| n_step_SARSA_FrozenLake | 5 | 5/5 | 1083 | 0.986 | - |

Source: results/summary.csv; curves: results/curves/

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-01_Classic_Tabular
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### C01 Multi-armed Bandit (ε-greedy)

Parent: - · Change: sample-average values + ε exploration

```text
Input  : k arms with unknown reward distributions R ~ N(q*(a), 1)
Parameters : ε, number of runs R_n, steps per run T
for run = 1, R_n do   (all runs are simulated in parallel)
    Initialize Q(a) ← 0, N(a) ← 0 for all a
    for t = 1, T do
        With probability ε select a random arm, otherwise A ← argmax_a Q(a)   (ties broken randomly)
        Pull arm A and observe reward R
        N(A) ← N(A) + 1
        Q(A) ← Q(A) + (1 / N(A)) [R − Q(A)]
    end for
end for
```

### C02 UCB

Parent: C01 · Change: upper-confidence-bound exploration

```text
Input  : k arms with unknown reward distributions R ~ N(q*(a), 1)
Parameters : exploration constant c, number of runs R_n, steps per run T   ◀
for run = 1, R_n do   (all runs are simulated in parallel)
    Initialize Q(a) ← 0, N(a) ← 0 for all a
    for t = 1, T do
        A ← argmax_a [Q(a) + c √(ln t / N(a))]   (an arm with N(a) = 0 is selected first)   ◀
        Pull arm A and observe reward R
        N(A) ← N(A) + 1
        Q(A) ← Q(A) + (1 / N(A)) [R − Q(A)]
    end for
end for
```

### C03 Gradient Bandit

Parent: C01 · Change: softmax over preferences + reward baseline

```text
Input  : k arms with unknown reward distributions R ~ N(q*(a), 1)
Parameters : step size α, number of runs R_n, steps per run T   ◀
for run = 1, R_n do   (all runs are simulated in parallel)
    Initialize preferences H(a) ← 0 for all a, average reward R̄ ← 0   ◀
    for t = 1, T do
        Sample A with π(a) = exp(H(a)) / Σ_b exp(H(b))
        Pull arm A and observe reward R
        R̄ ← R̄ + (R − R̄) / t   ◀
        H(A) ← H(A) + α (R − R̄)(1 − π(A)),   H(a) ← H(a) − α (R − R̄) π(a) for all a ≠ A   ◀
    end for
end for
```

### C04 Brute-force Search

Parent: - · Change: enumerate and evaluate deterministic action sequences

```text
Input  : deterministic environment (reset + step), start state s_0
Parameters : maximum plan length L_max
evaluated ← 0,  G_best ← −∞
for L = 1, L_max do
    for each action sequence (a_1, …, a_L) ∈ A^L do
        Run the sequence from s_0 (stop early at a terminal state) and record its return G
        evaluated ← evaluated + 1
        if G > G_best then G_best ← G and keep the sequence
    end for
    if G_best equals the maximum possible return then stop
end for
```

### D01 Policy Iteration

Parent: - · Change: alternate policy evaluation and greedy improvement (model p)

```text
Input  : MDP model p(s', r | s, a) (FrozenLake env.unwrapped.P)
Parameters : discount γ, accuracy threshold θ > 0
Initialize V(s) ← 0 and π(s) ← an arbitrary action for all s   ◀
repeat   ◀
    Policy evaluation: sweep V(s) ← Σ_{s', r} p(s', r | s, π(s)) [r + γ V(s')] until Δ < θ   ◀
    policy_stable ← True   ◀
    for each state s do   ◀
        old ← π(s),   π(s) ← argmax_a Σ_{s', r} p(s', r | s, a) [r + γ V(s')]   ◀
        if old ≠ π(s) then policy_stable ← False   ◀
    end for   ◀
until policy_stable   ◀
Output V ≈ v*, π ≈ π*   ◀
```

### D02 Value Iteration

Parent: D01 · Change: max backup instead of expectation

```text
Input  : MDP model p(s', r | s, a) (FrozenLake env.unwrapped.P)
Parameters : discount γ, accuracy threshold θ > 0
Initialize V(s) ← 0 for all s
repeat
    Δ ← 0
    for each state s do
        v ← V(s),   V(s) ← max_a Σ_{s', r} p(s', r | s, a) [r + γ V(s')]   ◀
        Δ ← max(Δ, |v − V(s)|)
    end for
until Δ < θ
Output π(s) ← argmax_a Σ_{s', r} p(s', r | s, a) [r + γ V(s')]  (≈ π*)   ◀
```

### D03 Monte Carlo Prediction

Parent: - · Change: first-visit average of returns

```text
Input  : policy π to evaluate (uniform random)
Parameters : discount γ, number of episodes M
Initialize V(s) ← 0 and Returns(s) ← empty list for all s
for episode = 1, M do
    Generate an episode S_0, A_0, R_1, …, S_{T−1}, A_{T−1}, R_T following π
    G ← 0
    for t = T − 1, T − 2, …, 0 do
        G ← γ G + R_{t+1}
        if S_t does not appear in S_0, …, S_{t−1} then
            Append G to Returns(S_t),   V(S_t) ← average(Returns(S_t))
    end for
end for
```

### D04 TD(0) Prediction

Parent: D03 · Change: one-step bootstrap

```text
Input  : policy π to evaluate (uniform random)
Parameters : step size α ∈ (0, 1], discount γ, number of episodes M   ◀
Initialize V(s) ← 0 for all s   ◀
for episode = 1, M do
    Initialize S (reset the environment)   ◀
    for each step of the episode (until S is terminal or truncated) do   ◀
        A ← action given by π for S   ◀
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)   ◀
        V(S) ← V(S) + α [R + γ (1 − d) V(S') − V(S)]   ◀
        S ← S'   ◀
    end for   ◀
end for
```

### D05 Monte Carlo Control

Parent: D03 · Change: average returns of (s, a) + ε-greedy improvement

```text
Parameters : ε schedule (decaying), discount γ, number of episodes M
Initialize Q(s, a) ← 0 and Returns(s, a) ← empty list for all s, a   ◀
for episode = 1, M do
    Generate an episode S_0, A_0, R_1, …, S_{T−1}, A_{T−1}, R_T following ε-greedy(Q)   ◀
    G ← 0
    for t = T − 1, T − 2, …, 0 do
        G ← γ G + R_{t+1}
        if (S_t, A_t) does not appear in (S_0, A_0), …, (S_{t−1}, A_{t−1}) then   ◀
            Append G to Returns(S_t, A_t),   Q(S_t, A_t) ← average(Returns(S_t, A_t))   ◀
    end for
    Decay ε   (the policy is ε-greedy(Q), so improving Q improves the policy)   ◀
end for
```

### D06 SARSA

Parent: D04 · Change: on-policy TD control

```text
Parameters : step size α ∈ (0, 1], ε schedule (decaying), discount γ, number of episodes M
Initialize Q(s, a) ← 0 for all s, a
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    Choose A from S using ε-greedy(Q)
    for each step of the episode (until S is terminal or truncated) do
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Choose A' from S' using ε-greedy(Q)
        Q(S, A) ← Q(S, A) + α [R + γ (1 − d) Q(S', A') − Q(S, A)]
        S ← S',  A ← A'
    end for
    Decay ε
end for
```

### D07 Q-Learning (Q-Table)

Parent: D06 · Change: off-policy max target

```text
Parameters : step size α ∈ (0, 1], ε schedule (decaying), discount γ, number of episodes M
Initialize Q(s, a) ← 0 for all s, a
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    for each step of the episode (until S is terminal or truncated) do
        Choose A from S using ε-greedy(Q)   ◀
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Q(S, A) ← Q(S, A) + α [R + γ (1 − d) max_a Q(S', a) − Q(S, A)]   ◀
        S ← S'   ◀
    end for
    Decay ε
end for
```

### D08 Expected SARSA

Parent: D06 · Change: expected value of the next action as the target

```text
Parameters : step size α ∈ (0, 1], ε schedule (decaying), discount γ, number of episodes M
Initialize Q(s, a) ← 0 for all s, a
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    for each step of the episode (until S is terminal or truncated) do
        Choose A from S using ε-greedy(Q)   (the next action is chosen at the next step)   ◀
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Q(S, A) ← Q(S, A) + α [R + γ (1 − d) Σ_a π(a | S') Q(S', a) − Q(S, A)],  π = ε-greedy(Q)   ◀
        S ← S'
    end for
    Decay ε
end for
```

### D09 SARSA(λ)

Parent: D06 · Change: eligibility traces

```text
Parameters : α, trace decay λ ∈ [0, 1], ε schedule, γ, number of episodes M   ◀
Initialize Q(s, a) ← 0 for all s, a
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    E(s, a) ← 0 for all s, a   ◀
    Choose A from S using ε-greedy(Q)
    for each step of the episode (until S is terminal or truncated) do
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Choose A' from S' using ε-greedy(Q)
        δ ← R + γ (1 − d) Q(S', A') − Q(S, A),   E(S, A) ← E(S, A) + 1   (accumulating trace)   ◀
        for all s, a:  Q(s, a) ← Q(s, a) + α δ E(s, a),   E(s, a) ← γ λ E(s, a)   ◀
        S ← S',  A ← A'
    end for
    Decay ε
end for
```

### D10 n-step SARSA

Parent: D06 · Change: n-step returns

```text
Parameters : α, number of steps n, ε schedule, γ, number of episodes M   ◀
Initialize Q(s, a) ← 0 for all s, a
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    Clear the n-step buffer of (S_t, A_t, R_{t+1})   ◀
    Choose A from S using ε-greedy(Q)
    for each step of the episode (until S is terminal or truncated) do
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Choose A' from S' using ε-greedy(Q)
        Store (S, A, R) in the buffer; if it holds n items, update its oldest (S_τ, A_τ):   ◀
            G ← Σ_{i=0}^{n−1} γ^i R_{τ+i+1} + γ^n (1 − d) Q(S', A'),   Q(S_τ, A_τ) ← Q(S_τ, A_τ) + α [G − Q(S_τ, A_τ)]
        S ← S',  A ← A'
    end for
    Update the remaining buffer items with shorter returns (bootstrap with Q(S', A') only if truncated)   ◀
    Decay ε
end for
```

### D11 Dyna-Q

Parent: D07 · Change: planning updates from a learned model

```text
Parameters : α, ε schedule, γ, number of episodes M, planning steps n   ◀
Initialize Q(s, a) ← 0 and Model(s, a) ← empty for all s, a   ◀
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    for each step of the episode (until S is terminal or truncated) do
        Choose A from S using ε-greedy(Q)
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Q(S, A) ← Q(S, A) + α [R + γ (1 − d) max_a Q(S', a) − Q(S, A)]
        Model(S, A) ← (R, S', d)   (deterministic environment)   ◀
        for i = 1, n do   ◀
            S_p ← random previously observed state,  A_p ← random action previously taken in S_p
            (R_p, S'_p, d_p) ← Model(S_p, A_p),   Q(S_p, A_p) ← Q(S_p, A_p) + α [R_p + γ (1 − d_p) max_a Q(S'_p, a) − Q(S_p, A_p)]
        S ← S'
    end for
    Decay ε
end for
```

### D12 Dyna-Q+

Parent: D11 · Change: exploration bonus for long-untried (s, a)

```text
Parameters : α, ε schedule, γ, number of episodes M, planning steps n, bonus κ   ◀
Initialize Q(s, a) ← 0 and Model(s, a) ← empty for all s, a
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    for each step of the episode (until S is terminal or truncated) do
        Choose A from S using ε-greedy(Q)
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Q(S, A) ← Q(S, A) + α [R + γ (1 − d) max_a Q(S', a) − Q(S, A)]
        Model(S, A) ← (R, S', d),   last_tried(S, A) ← t   (untried actions of a visited state: model (0, S, 0))   ◀
        for i = 1, n do   ◀
            S_p ← random previously observed state,  A_p ← random action (tried or not)
            (R_p, S'_p, d_p) ← Model(S_p, A_p),   R_p ← R_p + κ √(t − last_tried(S_p, A_p))   (exploration bonus)
            Q(S_p, A_p) ← Q(S_p, A_p) + α [R_p + γ (1 − d_p) max_a Q(S'_p, a) − Q(S_p, A_p)]
        S ← S'
    end for
    Decay ε
end for
```

### D13 Prioritized Sweeping

Parent: D11 · Change: update predecessors of large changes first

```text
Parameters : α, ε schedule, γ, number of episodes M, planning steps n, priority threshold θ   ◀
Initialize Q(s, a) ← 0, Model(s, a) ← empty, priority queue PQueue ← empty   ◀
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    for each step of the episode (until S is terminal or truncated) do
        Choose A from S using ε-greedy(Q)
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        P ← |R + γ (1 − d) max_a Q(S', a) − Q(S, A)|;  if P > θ then insert (S, A) into PQueue with priority P   ◀
        Model(S, A) ← (R, S', d)   (deterministic environment)
        for i = 1, n while PQueue is not empty do   ◀
            (S_p, A_p) ← pop the highest priority,  (R_p, S'_p, d_p) ← Model(S_p, A_p)
            Q(S_p, A_p) ← Q(S_p, A_p) + α [R_p + γ (1 − d_p) max_a Q(S'_p, a) − Q(S_p, A_p)]
            for all (S̄, Ā) predicted to lead to S_p: P̄ ← |R̄ + γ max_a Q(S_p, a) − Q(S̄, Ā)|; if P̄ > θ insert with priority P̄
        S ← S'
    end for
    Decay ε
end for
```

### C05 Softmax / Boltzmann Exploration

Parent: C01 · Change: softmax over value estimates

```text
Input  : k arms with unknown reward distributions R ~ N(q*(a), 1)
Parameters : temperature τ, number of runs R_n, steps per run T   ◀
for run = 1, R_n do   (all runs are simulated in parallel)
    Initialize Q(a) ← 0, N(a) ← 0 for all a
    for t = 1, T do
        Sample A with π(a) = exp(Q(a) / τ) / Σ_b exp(Q(b) / τ)   ◀
        Pull arm A and observe reward R
        N(A) ← N(A) + 1
        Q(A) ← Q(A) + (1 / N(A)) [R − Q(A)]
    end for
end for
```

### C06 Thompson Sampling

Parent: C01 · Change: act on a sample from the posterior

```text
Input  : k arms with unknown reward distributions R ~ N(q*(a), 1)
Parameters : prior N(μ_0, 1/τ_0) for every arm, number of runs R_n, steps per run T   ◀
for run = 1, R_n do   (all runs are simulated in parallel)
    Initialize posterior mean μ̂(a) ← μ_0, precision τ(a) ← τ_0 for all a   ◀
    for t = 1, T do
        Sample θ(a) ~ N(μ̂(a), 1 / τ(a)) for every arm, then A ← argmax_a θ(a)   ◀
        Pull arm A and observe reward R
        τ(A) ← τ(A) + 1   ◀
        μ̂(A) ← μ̂(A) + (R − μ̂(A)) / τ(A)   (Gaussian posterior with unit reward variance)   ◀
    end for
end for
```

### D15 Iterative Policy Evaluation

Parent: - · Change: repeated Bellman expectation backups

```text
Input  : MDP model p(s', r | s, a) (FrozenLake env.unwrapped.P), policy π to evaluate (uniform random)
Parameters : discount γ, accuracy threshold θ > 0
Initialize V(s) ← 0 for all s
repeat
    Δ ← 0
    for each state s do
        v ← V(s),   V(s) ← Σ_a π(a | s) Σ_{s', r} p(s', r | s, a) [r + γ V(s')]
        Δ ← max(Δ, |v − V(s)|)
    end for
until Δ < θ
Output V ≈ v_π
```

### D16 n-step Q-Learning

Parent: D07 · Change: n-step off-policy target (uncorrected)

```text
Parameters : α, number of steps n, ε schedule, γ, number of episodes M   ◀
Initialize Q(s, a) ← 0 for all s, a
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    Clear the n-step buffer of (S_t, A_t, R_{t+1})   ◀
    for each step of the episode (until S is terminal or truncated) do
        Choose A from S using ε-greedy(Q)   ◀
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Store (S, A, R) in the buffer; if it holds n items, update its oldest (S_τ, A_τ):   ◀
            G ← Σ_{i=0}^{n−1} γ^i R_{τ+i+1} + γ^n (1 − d) max_a Q(S', a),   Q(S_τ, A_τ) ← Q(S_τ, A_τ) + α [G − Q(S_τ, A_τ)]
            (uncorrected n-step Q: no importance sampling or tree backup)
        S ← S'   ◀
    end for
    Update the remaining buffer items with shorter returns (bootstrap with max_a Q(S', a) only if truncated)   ◀
    Decay ε
end for
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
