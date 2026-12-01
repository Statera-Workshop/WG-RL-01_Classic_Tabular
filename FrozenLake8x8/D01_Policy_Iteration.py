# -*- coding: utf-8 -*-
"""D01. Policy Iteration  ·  FrozenLake8x8   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Iterative Policy Evaluation  →  Policy Iteration
바뀐 것   : 평가 ↔ greedy 개선 반복
게임     : FrozenLake8x8-v1 {'is_slippery': False} 
실행     : python FrozenLake8x8/D01_Policy_Iteration.py --seed 10          (결과: runs/Policy_Iteration_FrozenLake8x8/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Policy Iteration   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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


NAME = "Policy_Iteration_FrozenLake8x8"
ENV_ID = "FrozenLake8x8-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)
CFG = dict(
    budget=1, gamma=0.99, theta=1e-08, eval_episodes=5,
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
# train(): 의사코드 순서 (환경 모델 p = env.unwrapped.P 사용)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    t0 = time.time()

    # [PC] Input  : MDP model p(s', r | s, a) (FrozenLake env.unwrapped.P)
    P = env.unwrapped.P                         # P[s][a] = [(prob, s', r, terminal), ...]
    nS, nA = env.observation_space.n, env.action_space.n

    def q_of(V, s, a):
        return sum(p * (r + gamma * (0.0 if done else V[s2])) for p, s2, r, done in P[s][a])

    # [PC] Parameters : discount γ, accuracy threshold θ > 0
    gamma, theta = cfg["gamma"], cfg["theta"]
    sweeps = 0
    # [PC] Initialize V(s) ← 0 and π(s) ← an arbitrary action for all s
    V = np.zeros(nS)
    policy = np.zeros(nS, dtype=int)
    improvements = 0
    # [PC] repeat
    while True:
        # [PC] Policy evaluation: sweep V(s) ← Σ_{s', r} p(s', r | s, π(s)) [r + γ V(s')] until Δ < θ
        while True:
            delta = 0.0
            for s in range(nS):
                v = V[s]
                V[s] = q_of(V, s, policy[s])
                delta = max(delta, abs(v - V[s]))
            sweeps += 1
            if delta < theta:
                break
        # [PC] policy_stable ← True
        policy_stable = True
        # [PC] for each state s do
        for s in range(nS):
            # [PC] old ← π(s),   π(s) ← argmax_a Σ_{s', r} p(s', r | s, a) [r + γ V(s')]
            old = policy[s]
            policy[s] = int(np.argmax([q_of(V, s, a) for a in range(nA)]))
            # [PC] if old ≠ π(s) then policy_stable ← False
            if old != policy[s]:
                policy_stable = False
        improvements += 1
        # [PC] until policy_stable
        if policy_stable:
            break
    # [PC] Output V ≈ v*, π ≈ π*
    extra = dict(policy_iterations=improvements)
    side = int(round(nS ** 0.5))
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "V.npy"), V)
    print("V:\n" + np.array2string(V.reshape(side, side), precision=3), flush=True)
    arrows = np.array(["<", "v", ">", "^"])[policy].reshape(side, side)
    print("policy:\n" + "\n".join("".join(row) for row in arrows), flush=True)
    np.save(os.path.join(out_dir, "policy.npy"), policy)
    success = 0
    for k in range(cfg["eval_episodes"]):                    # 의사코드 밖: greedy 정책을 실제 환경에서 확인
        s, _ = env.reset(seed=seed + 10_000 + k)
        while True:
            s, r, terminated, truncated, _ = env.step(int(policy[s]))
            if terminated or truncated:
                success += int(is_success(terminated, r))
                break
    finish(out_dir, dict(name=name, seed=seed, gamma=gamma, sweeps=sweeps, V_start=round(float(V[0]), 6),
                         greedy_success_rate=success / cfg["eval_episodes"], wall_sec=round(time.time() - t0, 3), **extra))
    env.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="unused (DP runs to convergence) (default: CFG['budget'])")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.budget or CFG["budget"], out, NAME)

