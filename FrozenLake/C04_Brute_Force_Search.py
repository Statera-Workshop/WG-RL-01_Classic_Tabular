# -*- coding: utf-8 -*-
"""C04. Brute-force Search  ·  FrozenLake   (단일 파일: 다른 모듈을 import하지 않음)

계보     : -  →  Brute-force Search
바뀐 것   : 결정적 행동열 전수 평가
게임     : FrozenLake-v1 {'is_slippery': False} 
실행     : python FrozenLake/C04_Brute_Force_Search.py --seed 10          (결과: runs/Brute_Force_Search_FrozenLake/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Brute-force Search   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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


NAME = "Brute_Force_Search_FrozenLake"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)
CFG = dict(
    budget=8, max_return=1.0,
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
# train(): 의사코드 순서
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    n_actions = env.action_space.n
    t0 = time.time()

    def rollout(plan):
        s, _ = env.reset(seed=seed)
        G = 0.0
        for a in plan:
            s, r, terminated, truncated, _ = env.step(a)
            G += float(r)
            if terminated or truncated:
                break
        return G

    # [PC] Input  : deterministic environment (reset + step), start state s_0
    # [PC] Parameters : maximum plan length L_max
    L_max = budget
    # [PC] evaluated ← 0,  G_best ← −∞
    evaluated, G_best, best_plan = 0, -np.inf, None
    per_length = []
    # [PC] for L = 1, L_max do
    for L in range(1, L_max + 1):
        n_before = evaluated
        # [PC] for each action sequence (a_1, …, a_L) ∈ A^L do
        for code in range(n_actions ** L):
            plan = [(code // n_actions ** i) % n_actions for i in range(L)]
            # [PC] Run the sequence from s_0 (stop early at a terminal state) and record its return G
            G = rollout(plan)
            # [PC] evaluated ← evaluated + 1
            evaluated += 1
            # [PC] if G > G_best then G_best ← G and keep the sequence
            if G > G_best:
                G_best, best_plan = G, plan
        per_length.append({"L": L, "sequences": evaluated - n_before, "best_return": G_best})
        print(f"[L={L}] sequences={evaluated - n_before} total={evaluated} best_return={G_best}", flush=True)
        # [PC] if G_best equals the maximum possible return then stop
        if G_best >= cfg["max_return"]:
            break
    env.close()
    names = ["LEFT", "DOWN", "RIGHT", "UP"]
    finish(out_dir, dict(name=name, seed=seed, evaluated=evaluated, best_return=G_best,
                         best_plan=[names[a] for a in best_plan], plan_length=len(best_plan),
                         per_length=per_length, wall_sec=round(time.time() - t0, 2)))


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="maximum plan length L_max (default: CFG['budget'])")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.budget or CFG["budget"], out, NAME)

