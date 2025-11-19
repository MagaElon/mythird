# mythird
Foundations of AI
# Bekzat Gulzhigit uulu — CSC 380 - HW 2 — Worked Alone
# Date: October 17, 2025
# HW#2 (MDP Frozen Lake) — Part 1 (fixed policies) + Part 2 (Value Iteration)

import math
import random
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

MAP_NAME = "8x8"
IS_SLIPPERY = True
SEEDS_FOR_POLICIES = [11, 22, 33, 44, 55]
EXPERIMENTS_PER_POLICY = 100
EPISODES_PER_EXPERIMENT = 10_000
MAX_STEPS_PER_EPISODE = 200
GAMMA = 1.0
THETA = 1e-4
RANDOM_SEED = 3802025

def get_transition_model(env):
    return env.unwrapped.P

def make_env():
    env = gym.make("FrozenLake-v1", map_name=MAP_NAME, is_slippery=IS_SLIPPERY)
    return env

ACTION_TO_ARROW = {0: "←", 1: "↓", 2: "→", 3: "↑"}

def policy_grid_str(policy: np.ndarray, nrow=8, ncol=8) -> str:
    lines = []
    for r in range(nrow):
        row = [ACTION_TO_ARROW[int(policy[r*ncol + c])] for c in range(ncol)]
        lines.append(" ".join(row))
    return "\n".join(lines)

def value_grid_str(values: np.ndarray, nrow=8, ncol=8) -> str:
    lines = []
    for r in range(nrow):
        row = [f"{values[r*ncol + c]:.3f}" for c in range(ncol)]
        lines.append(" ".join(row))
    return "\n".join(lines)

# Part 1: Fixed (random) policies

def make_random_fixed_policy(nS: int, nA: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, nA, size=nS, dtype=int)

def run_episodes_with_policy(env, policy: np.ndarray, episodes: int, max_steps: int, rng: np.random.Generator):
    goals = 0
    holes_or_fail = 0
    total_rewards = 0.0
    steps_for_goals = []

    for _ in range(episodes):
        s, _ = env.reset(seed=int(rng.integers(0, 10**9)))
        done = False
        steps = 0
        ep_reward = 0.0
        while not done and steps < max_steps:
            a = int(policy[s])
            s, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            ep_reward += r
            steps += 1
        total_rewards += ep_reward
        if ep_reward > 0:
            goals += 1
            steps_for_goals.append(steps)
        else:
            holes_or_fail += 1
    return goals, holes_or_fail, total_rewards, np.array(steps_for_goals, dtype=int)

def evaluate_policy_stats(env, policy: np.ndarray, experiments: int, episodes_per_exp: int, max_steps: int, seed_base: int):
    rng = np.random.default_rng(seed_base)
    goals_counts = []
    steps_all = []
    for _ in range(experiments):
        g, h, tr, steps = run_episodes_with_policy(env, policy, episodes_per_exp, max_steps, rng)
        goals_counts.append(g)
        steps_all.extend(list(steps))
    goals_counts = np.array(goals_counts, dtype=int)
    mean_goals = goals_counts.mean()
    sd_goals = goals_counts.std(ddof=1) if len(goals_counts) > 1 else 0.0
    return {
        "goals_counts": goals_counts,
        "mean_goals": float(mean_goals),
        "sd_goals": float(sd_goals),
        "steps_if_goal_all": np.array(steps_all, dtype=int),
    }

def plot_hist(data: np.ndarray, title: str, fname: str, xlabel: str):
    plt.figure()
    plt.hist(data, bins=30)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()

# Part 2: Value Iteration

def get_transition_model(env):
    return env.unwrapped.P

def value_iteration(env, gamma=1.0, theta=1e-4, max_iters=10000):
    nS = env.observation_space.n
    nA = env.action_space.n

    P = get_transition_model(env)

    terminal = np.zeros(nS, dtype=bool)
    for s in range(nS):
        is_term = True
        for a in range(nA):
            for (p, ns, r, done) in P[s][a]:
                if not done:
                    is_term = False
                    break
            if not is_term:
                break
        terminal[s] = is_term

    rng = np.random.default_rng(2025)
    V = rng.uniform(1e-6, 1e-3, size=nS)
    V[terminal] = 0.0

    it = 0
    while it < max_iters:
        delta = 0.0
        V_new = V.copy()
        for s in range(nS):
            if terminal[s]:
                V_new[s] = 0.0
                continue
            q_best = -1e18
            for a in range(nA):
                q = 0.0
                for (p, ns, r, done) in P[s][a]:
                    q += p * (r + gamma * V[ns])
                if q > q_best:
                    q_best = q
            delta = max(delta, abs(q_best - V[s]))
            V_new[s] = q_best
        V = V_new
        it += 1
        if delta < theta:
            break
    return V, it, terminal

def extract_policy_from_V(env, V: np.ndarray, gamma=1.0):
    nS = env.observation_space.n
    nA = env.action_space.n
    P = get_transition_model(env)

    policy = np.zeros(nS, dtype=int)
    for s in range(nS):
        q_best = -1e18
        a_best = 0
        for a in range(nA):
            q = 0.0
            for (p, ns, r, done) in P[s][a]:
                q += p * (r + gamma * V[ns])
            if q > q_best:
                q_best = q
                a_best = a
        policy[s] = a_best
    return policy

# Main

def main():
    np.set_printoptions(precision=3, suppress=True)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    env = make_env()
    nS = env.observation_space.n
    nA = env.action_space.n
    print(f"FrozenLake-v1 | map={MAP_NAME} | slippery={IS_SLIPPERY} | nS={nS} | nA={nA}")

    summary = []
    # -------- Part 1
    print("\n=== Part 1: Fixed Random Policies ===")
    results = []
    for seed in SEEDS_FOR_POLICIES:
        policy = make_random_fixed_policy(nS, nA, seed)
        stats = evaluate_policy_stats(
            env, policy,
            experiments=EXPERIMENTS_PER_POLICY,
            episodes_per_exp=EPISODES_PER_EXPERIMENT,
            max_steps=MAX_STEPS_PER_EPISODE,
            seed_base=RANDOM_SEED + seed
        )
        title = f"Part1 — Seed {seed} — Goals/Experiment (mean={stats['mean_goals']:.1f}, sd={stats['sd_goals']:.1f})"
        fname = f"part1_seed{seed}_goals_hist.png"
        plot_hist(stats["goals_counts"], title, fname, xlabel="Goals per experiment (10,000 episodes)")
        print(f"\nPolicy (seed {seed}):")
        print(policy_grid_str(policy, 8, 8))
        print(f"Saved: {fname}")
        results.append((seed, policy, stats))
        summary.append(f"Part1 seed={seed}: mean_goals={stats['mean_goals']:.2f}, sd={stats['sd_goals']:.2f}")

    results.sort(key=lambda x: x[2]["mean_goals"], reverse=True)
    top2 = results[:2]
    print("\nTop 2 policies by mean goals:")
    for rank, (seed, policy, stats) in enumerate(top2, 1):
        print(f"#{rank} seed {seed}: mean={stats['mean_goals']:.2f}, sd={stats['sd_goals']:.2f}")
        if len(stats["steps_if_goal_all"]) > 0:
            fname_steps = f"part1_seed{seed}_steps_hist.png"
            plot_hist(stats["steps_if_goal_all"], f"Part1 — Seed {seed} — Steps (successful episodes)", fname_steps, xlabel="Steps to reach Goal")
            print(f"Saved: {fname_steps}")

    # -------- Part 2
    print("\n=== Part 2: Value Iteration ===")

    V, iters, terminal_mask = value_iteration(env, gamma=GAMMA, theta=THETA)
    print(f"Converged in {iters} iterations.\n")
    print("Value grid (8×8):")
    vg = value_grid_str(V, 8, 8)
    print(vg)

    opt_policy = extract_policy_from_V(env, V, gamma=GAMMA)
    print("\nOptimal policy (8×8 arrows):")
    print(policy_grid_str(opt_policy, 8, 8))

    opt_stats = evaluate_policy_stats(
        env, opt_policy,
        experiments=EXPERIMENTS_PER_POLICY,
        episodes_per_exp=EPISODES_PER_EXPERIMENT,
        max_steps=MAX_STEPS_PER_EPISODE,
        seed_base=RANDOM_SEED + 999
    )
    title = f"Part2 — Optimal Policy — Goals/Experiment (mean={opt_stats['mean_goals']:.1f}, sd={opt_stats['sd_goals']:.1f})"
    fname = "part2_optimal_goals_hist.png"
    plot_hist(opt_stats["goals_counts"], title, fname, xlabel="Goals per experiment (10,000 episodes)")
    print(f"\nSaved: {fname}")
    if len(opt_stats["steps_if_goal_all"]) > 0:
        fname_steps = "part2_optimal_steps_hist.png"
        plot_hist(opt_stats["steps_if_goal_all"], "Part2 — Optimal Policy — Steps (successful episodes)", fname_steps, xlabel="Steps to reach Goal")
        print(f"Saved: {fname_steps}")

    with open("hw2_summary.txt", "w", encoding="utf-8") as f:
        f.write("CSC 380 — HW2 Summary (FrozenLake 8×8)\n")
        f.write("\n".join(summary))
        f.write("\n\nValue grid (8×8):\n")
        f.write(vg)
        f.write("\n\nOptimal policy (arrows):\n")
        f.write(policy_grid_str(opt_policy, 8, 8))
    print("\nWrote: hw2_summary.txt")

if __name__ == "__main__":
    main()
