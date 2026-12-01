# -*- coding: utf-8 -*-
"""D13. Prioritized Sweeping (Prioritized Value Iteration)  ·  FrozenLake   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Dyna-Q  →  Prioritized Sweeping (Prioritized Value Iteration)
바뀐 것   : 변화 큰 선행 상태부터 갱신
게임     : FrozenLake-v1 {'is_slippery': False} 
실행     : python FrozenLake/D13_Prioritized_Sweeping.py --seed 10          (결과: runs/Prioritized_Sweeping_FrozenLake/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Prioritized Sweeping (Prioritized Value Iteration)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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


NAME = "Prioritized_Sweeping_FrozenLake"
ENV_ID = "FrozenLake-v1"
ENV_KWARGS = {'is_slippery': False}
# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)
CFG = dict(
    budget=2000, alpha=0.1, gamma=0.99, eps_start=1.0,
    eps_end=0.01, eps_decay_frac=0.7, eval_every=100, eval_episodes=5,
    planning_steps=10, theta=0.0001,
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


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    nS, nA = env.observation_space.n, env.action_space.n

    def eps_greedy(s, eps):
        if rng.random() < eps:
            return int(rng.integers(nA))
        return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))      # 같은 값이면 무작위

    def act_greedy(s):
        return int(np.argmax(Q[s]))

    # [PC] Parameters : α, ε schedule, γ, number of episodes M, planning steps n, priority threshold θ
    alpha, gamma, M = cfg["alpha"], cfg["gamma"], budget
    eps, eps_end = cfg["eps_start"], cfg["eps_end"]
    eps_step = (cfg["eps_start"] - cfg["eps_end"]) / max(1, int(cfg["eps_decay_frac"] * M))
    n_plan = cfg["planning_steps"]
    theta = cfg["theta"]
    # [PC] Initialize Q(s, a) ← 0, Model(s, a) ← empty, priority queue PQueue ← empty
    Q = np.zeros((nS, nA))
    model = {}                                   # (s, a) -> (r, s', d)
    pqueue = []                                  # (-priority, s, a)
    predecessors = defaultdict(set)              # s' -> {(s, a)}
    total_step = 0
    # [PC] for episode = 1, M do
    for episode in range(1, M + 1):
        # [PC] Initialize S (reset the environment; seed only at the first episode)
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        ep_return, ep_len = 0.0, 0
        # [PC] for each step of the episode (until S is terminal or truncated) do
        while True:
            # [PC] Choose A from S using ε-greedy(Q)
            a = eps_greedy(s, eps)
            # [PC] Take action A, observe R, S' and d (d = 1 only if S' is terminal)
            s2, r, terminated, truncated, _ = env.step(a)
            r, d = float(r), float(terminated)
            total_step += 1
            ep_return += r
            ep_len += 1
            # [PC] P ← |R + γ (1 − d) max_a Q(S', a) − Q(S, A)|;  if P > θ then insert (S, A) into PQueue with priority P
            p = abs(r + gamma * (1 - d) * Q[s2].max() - Q[s, a])
            if p > theta:
                heapq.heappush(pqueue, (-p, s, a))
            # [PC] Model(S, A) ← (R, S', d)   (deterministic environment)
            model[(s, a)] = (r, s2, d)
            predecessors[s2].add((s, a))
            # [PC] for i = 1, n while PQueue is not empty do
            for _ in range(n_plan):
                if not pqueue:
                    break
                _, sp, ap = heapq.heappop(pqueue)
                rp, s2p, dp = model[(sp, ap)]
                Q[sp, ap] += alpha * (rp + gamma * (1 - dp) * Q[s2p].max() - Q[sp, ap])
                for (sb, ab) in predecessors[sp]:
                    rb, _, db = model[(sb, ab)]
                    pb = abs(rb + gamma * (1 - db) * Q[sp].max() - Q[sb, ab])
                    if pb > theta:
                        heapq.heappush(pqueue, (-pb, sb, ab))
            # [PC] S ← S'
            s = s2
            if terminated or truncated:
                break
        # [PC] Decay ε
        eps = max(eps_end, eps - eps_step)
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if episode % cfg["eval_every"] == 0:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
    env.close()
    np.save(os.path.join(out_dir, "Q.npy"), Q)
    rec.close()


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

