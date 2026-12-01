# WG-RL-01 Classic_Tabular

> 강화학습 워킹 그룹 저장소 · 서적 위치: Vol10 Ch01~05 · 실행 장비: Windows CPU · 게임: FrozenLake, 10-armed testbed

밴딧·DP·MC·TD·Dyna (표 기반).

이 README의 모델 정보는 워킹 그룹 모델 리스트(엑셀)에서 자동으로 만들었고, 의사코드는 각 코드 파일 머리에서 가져왔습니다.

## 모델

| ID | 알고리즘 | 기준 → 바뀐 것 | 코드 (게임별 단일 파일) | 상태 | WikiDocs | 서적 |
|---|---|---|---|---|---|---|
| C01 | Multi-armed Bandit (ε-greedy) | - → 표본 평균 가치 + ε 탐색 | [Bandit10](Bandit10/C01_Epsilon_Greedy_Bandit.py) | 완료 | C_01 | V10 01_02 |
| C02 | UCB | C01 → 신뢰 상한으로 탐색 | [Bandit10](Bandit10/C02_UCB_Bandit.py) | 완료 | C_01 | V10 01_04 |
| C03 | Gradient Bandit | C01 → 선호도 softmax + 보상 기준선 | [Bandit10](Bandit10/C03_Gradient_Bandit.py) | 완료 | C_01 | V10 01_03 |
| C04 | Brute-force Search | - → 결정적 정책 열거·평가 | [FrozenLake](FrozenLake/C04_Brute_Force_Search.py) | 완료 | C_02, D(Tab)_01 | V10 01_06 |
| D01 | Policy Iteration | - → 정책 평가 ↔ 개선 반복 (모델 P 사용) | [FrozenLake](FrozenLake/D01_Policy_Iteration.py)<br>[FrozenLake8x8](FrozenLake8x8/D01_Policy_Iteration.py) | 완료 | D_A0/A2/A4/A6 | V10 03_02 |
| D02 | Value Iteration | D01 → 평가 1회 + greedy 개선 결합 | [FrozenLake](FrozenLake/D02_Value_Iteration.py)<br>[FrozenLake8x8](FrozenLake8x8/D02_Value_Iteration.py) | 완료 | D_A1/A3/A5/A7 | V10 03_03 |
| D03 | Monte Carlo Prediction | - → episode 반환 평균으로 V 추정 | [FrozenLake](FrozenLake/D03_MC_Prediction.py) | 완료 | D(Tab)_03 | V10 04_01 |
| D04 | TD(0) Prediction | D03 → 1-step bootstrap으로 V 추정 | [FrozenLake](FrozenLake/D04_TD0_Prediction.py) | 완료 | D(Tab)_04 | V10 05_01 |
| D05 | Monte Carlo Control | D03 → ε-soft 정책 개선 | [FrozenLake](FrozenLake/D05_MC_Control.py) | 완료 | D(Tab)_05 | V10 04_02 |
| D06 | SARSA | D04 → on-policy TD 제어 | [FrozenLake](FrozenLake/D06_SARSA.py) | 완료 | D(Tab)_06.01/06.06 | V10 05_02 |
| D07 | Q-Learning (Q-Table) | D06 → off-policy max 목표 | [FrozenLake](FrozenLake/D07_Q_Learning.py)<br>[FrozenLake8x8](FrozenLake8x8/D07_Q_Learning.py)<br>[Taxi](Taxi/D07_Q_Learning.py) | 완료 | D(Tab)_06.02/06.07/06.13, E-12 | V10 05_05 |
| D08 | Expected SARSA | D06 → 다음 행동 기댓값 목표 | [FrozenLake](FrozenLake/D08_Expected_SARSA.py) | 완료 |  | V10 05_05 |
| D09 | SARSA(λ) | D06 → eligibility trace | [FrozenLake](FrozenLake/D09_SARSA_Lambda.py) | 완료 | D(Tab)_06.03/06.08 | V10 05_03 |
| D10 | n-step SARSA | D06 → n-step 반환 | [FrozenLake](FrozenLake/D10_n_step_SARSA.py) | 완료 | D(Tab)_06.04/06.09 | V10 05_04 |
| D11 | Dyna-Q | D07 → 학습한 모델로 계획 갱신 | [FrozenLake](FrozenLake/D11_Dyna_Q.py) | 완료 | D(Tab)_06.05/06.10 | V10 05_07 |
| D12 | Dyna-Q+ | D11 → 오래 안 간 상태에 탐색 보너스 | [FrozenLake](FrozenLake/D12_Dyna_Q_Plus.py) | 완료 | D(Tab)_06.11 | V10 05_07 |
| D13 | Prioritized Sweeping (Prioritized Value Iteration) | D11 → 변화 큰 선행 상태부터 갱신 | [FrozenLake](FrozenLake/D13_Prioritized_Sweeping.py) | 완료 | D(Tab)_06.12 | V10 05_07 |
| C05 | Softmax / Boltzmann Exploration | C01 → 가치의 softmax로 확률적 선택 | [Bandit10](Bandit10/C05_Softmax_Bandit.py) | 완료 |  | V10 01_03 |
| C06 | Thompson Sampling | C01 → 사후 분포 표본으로 선택 (Beta-Bernoulli / Gaussian) | [Bandit10](Bandit10/C06_Thompson_Sampling.py) | 완료 |  | V10 01_05 |
| D15 | Iterative Policy Evaluation | - → 고정 정책의 V를 Bellman 기대 방정식 반복으로 | [FrozenLake](FrozenLake/D15_Iterative_Policy_Evaluation.py) | 완료 |  | V10 03_01 |
| D16 | n-step Q-Learning | D07 → n-step off-policy 목표 (tree backup 비교) | [FrozenLake](FrozenLake/D16_n_step_Q_Learning.py) | 완료 |  | V10 05_06 |

모델 21개 중 코드가 있는 모델 21개.

## 결과 (보고 시드 10~14)

| 실행 이름 | 시드 수 | 판정 통과 | 통과 episode 평균 | 최종 100 ep 평균 | 기타 지표 (평균) |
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

원본: results/summary.csv, 곡선: results/curves/

## 실행 (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-01_Classic_Tabular
python <게임 폴더>\<ID>_<알고리즘>.py --seed 10
```

결과는 `runs/<알고리즘>_<게임>/seed<k>/`에 `summary.json`, `train.csv`(또는 알고리즘별 CSV), `curve.png`로 남습니다. 같은 결과 폴더가 있으면 건너뜁니다.

## 코드 규칙

- 알고리즘 × 게임마다 파일 하나이고, 다른 모듈을 import하지 않습니다.
- `train()` 안의 `# [PC] ...` 주석은 의사코드의 같은 줄이며, 의사코드 순서대로 내려갑니다.
- 학습 목표에는 `terminated`만 종료로 쓰고 시간 절단(`truncated`)은 bootstrap합니다. 시드는 첫 reset에만 줍니다.
- 판정: 학습 episode 100개 이동 평균 ≥ Gymnasium `reward_threshold` (FrozenLake는 `is_slippery=False`).
- 코드는 WG-RL-13의 `tools/build_single.py`가 공통 블록에서 생성합니다. 수정은 생성기에서 합니다.

## 의사코드

들여쓰기 1단계 = 공백 4칸, ◀ = 기준 알고리즘 대비 바뀐 줄.

### C01 Multi-armed Bandit (ε-greedy)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: - · 바뀐 것: 표본 평균 가치 + ε 탐색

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

### C02 UCB   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: C01 · 바뀐 것: 신뢰 상한으로 탐색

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

### C03 Gradient Bandit   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: C01 · 바뀐 것: 선호도 softmax + 보상 기준선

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

### C04 Brute-force Search   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: - · 바뀐 것: 결정적 정책 열거·평가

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

### D01 Policy Iteration   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: - · 바뀐 것: 정책 평가 ↔ 개선 반복 (모델 P 사용)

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

### D02 Value Iteration   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D01 · 바뀐 것: 평가 1회 + greedy 개선 결합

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

### D03 Monte Carlo Prediction   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: - · 바뀐 것: episode 반환 평균으로 V 추정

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

### D04 TD(0) Prediction   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D03 · 바뀐 것: 1-step bootstrap으로 V 추정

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

### D05 Monte Carlo Control   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D03 · 바뀐 것: ε-soft 정책 개선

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

### D06 SARSA   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D04 · 바뀐 것: on-policy TD 제어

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

### D07 Q-Learning (Q-Table)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D06 · 바뀐 것: off-policy max 목표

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

### D08 Expected SARSA   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D06 · 바뀐 것: 다음 행동 기댓값 목표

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

### D09 SARSA(λ)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D06 · 바뀐 것: eligibility trace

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

### D10 n-step SARSA   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D06 · 바뀐 것: n-step 반환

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

### D11 Dyna-Q   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D07 · 바뀐 것: 학습한 모델로 계획 갱신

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

### D12 Dyna-Q+   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D11 · 바뀐 것: 오래 안 간 상태에 탐색 보너스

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

### D13 Prioritized Sweeping (Prioritized Value Iteration)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D11 · 바뀐 것: 변화 큰 선행 상태부터 갱신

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

### C05 Softmax / Boltzmann Exploration   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: C01 · 바뀐 것: 가치의 softmax로 확률적 선택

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

### C06 Thompson Sampling   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: C01 · 바뀐 것: 사후 분포 표본으로 선택 (Beta-Bernoulli / Gaussian)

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

### D15 Iterative Policy Evaluation   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: - · 바뀐 것: 고정 정책의 V를 Bellman 기대 방정식 반복으로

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

### D16 n-step Q-Learning   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)

기준: D07 · 바뀐 것: n-step off-policy 목표 (tree backup 비교)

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

## 출처

- 목차: WikiDocs 7888 (Deep Learning Bible 강화학습)
- 모델 리스트: RL_Model_List.xlsx
