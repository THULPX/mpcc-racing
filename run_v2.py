"""Friction and curvature preview. Calibrate only on separate friction settings."""

from run import *

out = Path("results_v2")
out.mkdir(exist_ok=True)


@njit
def preview(z, s, prev, mu, weight, buffer):
    best = 1e30
    cmd = (0.0, 0.0)
    fallback = True
    k = int(s / ds) % N
    for a in (-3.5, -1.5, 0.0, 1.5, 3.0):
        for j in range(-5, 6):
            delta = min(0.48, max(-0.48, prev + 0.045 * j))
            for b in range(3):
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
                    u += dt * (x[3] * (0.94 + 0.06 * b))
                    n = int(u / ds + 0.5) % N
                    dx = x[0] - P[n, 0]
                    dy = x[1] - P[n, 1]
                    ec = dy * math.cos(heading[n]) - dx * math.sin(heading[n])
                    el = dx * math.cos(heading[n]) + dy * math.sin(heading[n])
                    bad = max(bad, abs(ec) - buffer)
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


@njit
def pace(s, mu, gain):
    # Look ahead up to 12 metres, accounting for the distance needed to slow down.
    cap = 100.0
    for j in range(25):
        d = j * 0.5
        k = abs(curv[int((s + d) / ds) % N])
        cap = min(cap, mu * 9.81 / (k + 0.01) + 2 * 3.0 * d)
    return min(7.0, max(2.6, gain * cap / 32.0))


def simulate(mu, start, gain, buffer):
    k = int(start / ds) % N
    z = (P[k, 0], P[k, 1], heading[k], 4.0, 0.0, 0.0)
    prev = 0.0
    s = start
    rows = []
    for i in range(720):
        t = time.perf_counter_ns()
        w = pace(s, mu, gain) if mu >= 0.75 else 3.0
        cmd, fb = preview(z, s, prev, mu, w, buffer if mu >= 0.75 else 1.25)
        ms = (time.perf_counter_ns() - t) / 1e6
        z = step(z, *cmd, mu)
        prev = cmd[0]
        s, e = locate(z, s)
        rows.append([i, *z, s - start, e, *cmd, w, int(fb), ms])
        if s - start >= L or e > 2.5:
            break
    return np.array(rows)


def stats(a):
    return dict(
        finish=int(a[-1, 7] >= L),
        duration=len(a) * dt,
        progress=a[-1, 7],
        speed=a[-1, 7] / (len(a) * dt),
        rmse=np.sqrt(np.mean(a[:, 8] ** 2)),
        breaches=int((a[:, 8] > 1.25).sum()),
        fallback=int(a[:, 12].sum()),
        p95_ms=np.percentile(a[:, 13], 95),
        max_error=a[:, 8].max(),
    )


def main():
    q = np.loadtxt("results/q.csv", delimiter=",")
    configs = [(g, b) for g in [3.0, 4.0, 5.0, 6.0, 7.0] for b in [0.90, 1.10]]
    cal = []
    for g, b in configs:
        for mu in [0.55, 0.7, 0.85, 1.0]:
            a = simulate(mu, 0.16 * L, g, b)
            cal.append(dict(gain=g, buffer=b, mu=mu, **stats(a)))
        print(
            "calibration",
            g,
            b,
            [(round(r["duration"], 1), r["breaches"], round(r["max_error"], 2)) for r in cal[-4:]],
            flush=True,
        )
    df = pd.DataFrame(cal)
    df.to_csv(out / "calibration.csv", index=False)
    score = df.assign(
        loss=10000 * (1 - df.finish) + 100 * df.breaches + df.duration + 0.5 * df.rmse
    )
    g, b = score.groupby(["gain", "buffer"]).loss.sum().idxmin()
    print("selected", g, b)
    rows = []
    episode("MPCC", 0.8, 0.0, q)
    for mu in [0.60, 0.80, 0.95, 0.65, 0.78, 0.90]:
        for start in [0.0, L / 3, 2 * L / 3]:
            for mode in ["MPCC", "RL", "preview"]:
                a = simulate(mu, start, g, b) if mode == "preview" else episode(mode, mu, start, q)
                pd.DataFrame(
                    a,
                    columns="tick x y yaw vx vy r progress error steer accel weight fallback solve_ms".split(),
                ).to_csv(out / f"{mode}_{mu}_{int(start)}.csv", index=False)
                rows.append(
                    dict(
                        mode=mode,
                        mu=mu,
                        start=start,
                        gain=g if mode == "preview" else 0,
                        buffer=b if mode == "preview" and mu >= 0.75 else 1.25,
                        **stats(a),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    print(df.groupby(["mode", "mu"]).mean().to_string())


if __name__ == "__main__":
    main()
