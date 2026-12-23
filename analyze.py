from pathlib import Path
import os, numpy as np, pandas as pd

os.chdir(Path(__file__).resolve().parent)
out = Path("results_v2")


def read(name="runs"):
    return pd.read_csv(out / (name + ".csv"))


def save(df, name):
    print(name, df.to_string())
    df.to_csv(out / (name + ".csv"))


a = read()
assert len(a) == 54
for r in a.itertuples():
    t = read(f"{r.mode}_{r.mu}_{int(r.start)}")
    assert np.isclose(len(t) * 0.1, r.duration) and (t.error > 1.25).sum() == r.breaches
    assert np.isclose((t.error.pow(2).mean()) ** 0.5, r.rmse) and np.isclose(
        t.solve_ms.quantile(0.95), r.p95_ms
    )
    assert int(t.progress.iloc[-1] >= 178.42464) == r.finish
a["split"] = np.where(a.mu.isin([0.6, 0.8, 0.95]), "original", "added")


def agg(x):
    return x.agg(
        finish=("finish", "sum"),
        time=("duration", "mean"),
        rmse=("rmse", "mean"),
        breaches=("breaches", "sum"),
        fallback=("fallback", "sum"),
        ms=("p95_ms", "mean"),
    )


save(agg(a.groupby(["split", "mode"])), "summary")
save(agg(a.groupby(["mu", "mode"])), "friction")
