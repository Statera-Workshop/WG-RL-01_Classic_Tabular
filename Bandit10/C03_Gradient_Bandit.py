# -*- coding: utf-8 -*-
"""C03. Gradient Bandit  ·  Bandit10   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Softmax / Boltzmann Exploration  →  Gradient Bandit
바뀐 것   : 선호도 softmax + 보상 기준선
게임     : 10-armed testbed (자체 구현, Sutton & Barto 2장) 
실행     : python Bandit10/C03_Gradient_Bandit.py --seed 10          (결과: runs/Gradient_Bandit_Bandit10/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Gradient Bandit   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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


NAME = "Gradient_Bandit_Bandit10"
# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)
CFG = dict(
    budget=1000, k=10, runs=2000, eps=0.1,
    c=2.0, tau=0.2, alpha=0.1, mu0=0.0,
    tau0=1.0,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 성공 판정, 결과 기록
# ======================================================================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def is_success(terminated, reward):
    """MountainCar·Acrobot·Taxi: 목표 도달 = terminated."""
    return bool(terminated)


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 알고리즘(밴딧, 탐색, DP, 예측)의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# train(): 의사코드 순서 (모든 run을 numpy 배열로 동시에 진행)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    k, runs, T = cfg["k"], cfg["runs"], budget
    q_star = rng.normal(0.0, 1.0, size=(runs, k))                 # 10-armed testbed
    best = q_star.argmax(1)
    rows = np.arange(runs)

    def argmax_random_ties(x):
        return (x + 1e-9 * rng.random(x.shape)).argmax(1)

    # [PC] Input  : k arms with unknown reward distributions R ~ N(q*(a), 1)
    # [PC] Parameters : step size α, number of runs R_n, steps per run T
    alpha = cfg["alpha"]
    avg_reward, pct_optimal = np.zeros(T), np.zeros(T)
    # [PC] for run = 1, R_n do   (all runs are simulated in parallel)
    # [PC] Initialize preferences H(a) ← 0 for all a, average reward R̄ ← 0
    H = np.zeros((runs, k))
    r_bar = np.zeros(runs)
    # [PC] for t = 1, T do
    for t in range(1, T + 1):
        # [PC] Sample A with π(a) = exp(H(a)) / Σ_b exp(H(b))
        p = np.exp(H - H.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        A = (p.cumsum(1) > rng.random((runs, 1))).argmax(1)
        # [PC] Pull arm A and observe reward R
        R = rng.normal(q_star[rows, A], 1.0)
        # [PC] R̄ ← R̄ + (R − R̄) / t
        r_bar += (R - r_bar) / t
        # [PC] H(A) ← H(A) + α (R − R̄)(1 − π(A)),   H(a) ← H(a) − α (R − R̄) π(a) for all a ≠ A
        one_hot = np.zeros((runs, k))
        one_hot[rows, A] = 1.0
        H += alpha * (R - r_bar)[:, None] * (one_hot - p)
        avg_reward[t - 1] = R.mean()
        pct_optimal[t - 1] = (A == best).mean()

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "curve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "avg_reward", "pct_optimal"])
        w.writerows([(i + 1, round(a, 5), round(b, 5)) for i, (a, b) in enumerate(zip(avg_reward, pct_optimal))])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(avg_reward)
        ax[0].set_title(f"{name}: average reward")
        ax[1].plot(pct_optimal)
        ax[1].set_title("% optimal action")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "curve.png"), dpi=100)
        plt.close(fig)
    except Exception as ex:
        print(f"[plot] skipped: {ex}")
    finish(out_dir, dict(name=name, seed=seed, runs=runs, steps=T,
                         final_avg_reward=round(float(avg_reward[-100:].mean()), 4),
                         final_pct_optimal=round(float(pct_optimal[-100:].mean()), 4)))


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="steps per run (default: CFG['budget'])")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.budget or CFG["budget"], out, NAME)

