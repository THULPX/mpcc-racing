"""Sampled MPCC with dynamic single-track plant and tabular Q learning."""

import os, json, time, math
from pathlib import Path

os.chdir(Path(__file__).parent)
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from numba import njit

raw = json.load(open("upstream/MPCC/C++/Params/track.json"))
p = np.array([raw["X"], raw["Y"]]).T * 10
p = np.vstack([p, p[0]])
arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
L = arc[-1]
N = 5000
ds = L / N
P = gaussian_filter1d(
    CubicSpline(arc, p, bc_type="periodic")(np.arange(N) * ds), 5, axis=0, mode="wrap"
)
tangent = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
heading = np.arctan2(tangent[:, 1], tangent[:, 0])
curv = gaussian_filter1d(np.gradient(np.unwrap(heading), ds), 12, mode="wrap")
dt = 0.1


@njit
def step(z, delta, a, mu):
    x, y, h, v, w, r = z
    for _ in range(10):
        # Tire forces per unit mass with friction-circle saturation.
        cap = math.sqrt(max(0.01, (mu * 9.81) ** 2 - a * a))
        f = 0.5 * cap * math.tanh(18 * (delta - math.atan2(w + 0.32 * r, v)))
        b = 0.5 * cap * math.tanh(-18 * math.atan2(w - 0.32 * r, v))
        x += 0.01 * (v * math.cos(h) - w * math.sin(h))
        y += 0.01 * (v * math.sin(h) + w * math.cos(h))
        h += 0.01 * r
        w += 0.01 * (f * math.cos(delta) + b - v * r)
        r += 0.01 * 0.32 * (f * math.cos(delta) - b) / 0.14
        v = min(11.0, max(2.0, v + 0.01 * (a + w * r - f * math.sin(delta))))
    return (x, y, h, v, w, r)


@njit
def locate(z, s):
    k = int(s / ds)
    best = 1e20
    j = k
    for i in range(k - 45, k + 60):
        d = (z[0] - P[i % N, 0]) ** 2 + (z[1] - P[i % N, 1]) ** 2
        if d < best:
            j = i
            best = d
    return j * ds, math.sqrt(best)


@njit
def state(s, mu):
    turn = 0.0
    for i in range(1, 17):
        turn = max(turn, abs(curv[int((s + i * 0.5) / ds) % N]))
    return int(mu >= 0.75) * 3 + int(turn > 0.06) + int(turn > 0.15)


@njit
def solve(z, s, prev, mu, weight, mpc):
    best = 1e30
    cmd = (0.0, 0.0)
    fallback = True
    k = int(s / ds) % N
    for a in (-3.5, -1.5, 0.0, 1.5, 3.0):
        for j in range(-5, 6):
            delta = min(0.48, max(-0.48, prev + 0.045 * j))
            for b in range(1 if mpc else 3):
                x = z
                u = s
                cost = 0.9 * a * a + 120 * (delta - prev) ** 2
                bad = 0.0
                ec = 0.0
                for i in range(12):
                    steer = (
                        delta
                        if i < 3
                        else min(
                            0.48,
                            max(
                                -0.48,
                                math.atan(0.64 * curv[int(u / ds) % N])
                                + 0.55 * math.sin(heading[int(u / ds) % N] - x[2])
                                - 0.23 * ec,
                            ),
                        )
                    )
                    x = step(x, steer, a, mu)
                    u += dt * (5.5 if mpc else x[3] * (0.94 + 0.06 * b))
                    n = int(u / ds + 0.5) % N
                    dx = x[0] - P[n, 0]
                    dy = x[1] - P[n, 1]
                    ec = dy * math.cos(heading[n]) - dx * math.sin(heading[n])
                    el = dx * math.cos(heading[n]) + dy * math.sin(heading[n])
                    bad = max(bad, abs(ec) - 1.25)
                    cost += (
                        6 * ec**2
                        + 3 * el**2
                        + 2 * (1 - math.cos(x[2] - heading[n]))
                        + 0.05 * (x[3] - 5.5) ** 2
                    )
                cost += 1e5 * (bad > 0) + 1e4 * bad**2 - weight * (u - s)
                if cost < best:
                    best = cost
                    cmd = (delta, a)
                    fallback = bad > 0
    return cmd, fallback


weights = np.array([0.0, 3.0, 9.0])


def episode(mode, mu, offset, q, rng=None):
    k = int(offset / ds) % N
    s = offset
    prev = 0.0
    z = (P[k, 0], P[k, 1], heading[k], 4.0, 0.0, 0.0)
    train = rng is not None
    trace = []
    for it in range(720):
        t = time.perf_counter_ns()
        st = state(s, mu)
        if it % 6 == 0:
            act = int(rng.integers(3)) if train and rng.random() < 0.35 else int(q[st].argmax())
            prior = st
            reward = 0.0
        weight = 0.0 if mode == "MPC" else (3.0 if mode == "MPCC" else weights[act])
        cmd, fb = solve(z, s, prev, mu, weight, mode == "MPC")
        ms = (time.perf_counter_ns() - t) / 1e6
        z = step(z, *cmd, mu)
        prev = cmd[0]
        u, e = locate(z, s)
        reward += u - s - 1.2 * e * e - 3 * int(e > 1.25) - 0.05 * fb
        s = u
        trace.append([it, *z, s - offset, e, *cmd, weight, int(fb), ms])
        done = s - offset >= L or e > 2.5 or it == 719
        if train and (it % 6 == 5 or done):
            target = reward + (0.82 * q[state(s, mu)].max() if not done else 0)
            q[prior, act] += 0.2 * (target - q[prior, act])
        if done:
            break
    return np.array(trace)


def main():
    rng = np.random.default_rng(64)
    q = np.zeros((6, 3))
    history = []
    for ep in range(24):
        a = episode(
            "RL", float(rng.choice([0.55, 0.7, 0.85, 1.0])), float(rng.uniform(0, L)), q, rng
        )
        history.append([ep, len(a), a[-1, 7], a[:, 8].max()])
        if ep % 6 == 0:
            print(ep, history[-1], q.argmax(1), flush=True)
    np.savetxt("results/q.csv", q, delimiter=",")
    pd.DataFrame(history, columns=["episode", "steps", "progress", "max_error"]).to_csv(
        "results/train.csv", index=False
    )
    rows = []
    for mu in [0.6, 0.8, 0.95]:
        for start in [0.0, L / 3, 2 * L / 3]:
            for mode in ["MPC", "MPCC", "RL"]:
                a = episode(mode, mu, start, q)
                pd.DataFrame(
                    a,
                    columns="tick x y yaw vx vy r progress error steer accel weight fallback solve_ms".split(),
                ).to_csv(f"results/{mode}_{mu}_{int(start)}.csv", index=False)
                rows.append(
                    dict(
                        mode=mode,
                        mu=mu,
                        start=start,
                        finish=int(a[-1, 7] >= L),
                        duration=len(a) * dt,
                        progress=a[-1, 7],
                        speed=a[-1, 7] / (len(a) * dt),
                        rmse=np.sqrt(np.mean(a[:, 8] ** 2)),
                        breaches=int((a[:, 8] > 1.25).sum()),
                        fallback=int(a[:, 12].sum()),
                        p95_ms=np.percentile(a[:, 13], 95),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv("results/runs.csv", index=False)
    print(L, out.groupby(["mode", "mu"]).mean().to_string())


if __name__ == "__main__":
    main()
