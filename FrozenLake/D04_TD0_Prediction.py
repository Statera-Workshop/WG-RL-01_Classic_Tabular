# -*- coding: utf-8 -*-
"""D04. TD(0) Prediction  ·  FrozenLake   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Monte Carlo Prediction  →  TD(0) Prediction
바뀐 것   : 1-step bootstrap
게임     : FrozenLake-v1 {'is_slippery': False} 
실행     : python FrozenLake/D04_TD0_Prediction.py --seed 10          (결과: runs/TD0_Prediction_FrozenLake/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — TD(0) Prediction   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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
"""

import argparse
import csv
import heapq
import json
import os
import random
import time
from collections import defaultdict, deque

import numpy as np
import gymnasium as gym


NAME = "TD0_Prediction_FrozenLake"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)
CFG = dict(
    budget=5000, gamma=0.9, alpha=0.05, log_every=100,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 성공 판정, 결과 기록
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def is_success(terminated, reward):
    """FrozenLake: 구멍에 빠져도 terminated이므로 보상 > 0(목표 도착)일 때만 성공."""
    return bool(terminated and reward > 0)


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 알고리즘(밴딧, 탐색, DP, 예측)의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 의사코드 밖: 비교 기준 v_π (모델로 정확히 계산)
# ======================================================================
def reference_v(env, gamma, theta=1e-10):
    P, nS, nA = env.unwrapped.P, env.observation_space.n, env.action_space.n
    V = np.zeros(nS)
    while True:
        delta = 0.0
        for s in range(nS):
            v = V[s]
            V[s] = sum(p * (r + gamma * (0.0 if done else V[s2])) for a in range(nA) for p, s2, r, done in P[s][a]) / nA
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            return V


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    nS, nA = env.observation_space.n, env.action_space.n
    t0 = time.time()

    # [PC] Input  : policy π to evaluate (uniform random)
    pi = lambda s: int(rng.integers(nA))
    # [PC] Parameters : step size α ∈ (0, 1], discount γ, number of episodes M
    alpha, gamma, M = cfg["alpha"], cfg["gamma"], budget
    # [PC] Initialize V(s) ← 0 for all s
    V = np.zeros(nS)
    v_true = reference_v(env, gamma)
    log = []
    # [PC] for episode = 1, M do
    for episode in range(1, M + 1):
        # [PC] Initialize S (reset the environment)
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC] for each step of the episode (until S is terminal or truncated) do
        while True:
            # [PC] A ← action given by π for S
            a = pi(s)
            # [PC] Take action A, observe R, S' and d (d = 1 only if S' is terminal)
            s2, r, terminated, truncated, _ = env.step(a)
            d = float(terminated)
            # [PC] V(S) ← V(S) + α [R + γ (1 − d) V(S') − V(S)]
            V[s] += alpha * (float(r) + gamma * (1.0 - d) * V[s2] - V[s])
            # [PC] S ← S'
            s = s2
            if terminated or truncated:
                break
        if episode % cfg["log_every"] == 0 or episode == M:
            rmse = float(np.sqrt(np.mean((V - v_true) ** 2)))
            log.append((episode, rmse))
    env.close()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "rmse.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "rmse_vs_true_v"])
        w.writerows(log)
    np.save(os.path.join(out_dir, "V.npy"), V)
    finish(out_dir, dict(name=name, seed=seed, episodes=M, final_rmse=round(log[-1][1], 6),
                         V_start=round(float(V[0]), 6), true_V_start=round(float(v_true[0]), 6),
                         wall_sec=round(time.time() - t0, 2)))


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="number of episodes (default: CFG['budget'])")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.budget or CFG["budget"], out, NAME)

