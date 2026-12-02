"""Mean and 95% confidence interval over seeds (Student t).

    python -m itsbench.summarize results/<run>/rows.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats


def ci95(x: pd.Series) -> pd.Series:
    x = x.dropna()
    n = len(x)
    m = x.mean()
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return pd.Series({"mean": m, "ci95": h, "n_seeds": n})


def summarize(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    keys = [c for c in df.columns if c not in ("seed", "value")]
    df[keys] = df[keys].astype(object).fillna("")
    return df.groupby(keys)["value"].apply(ci95).unstack().reset_index()


if __name__ == "__main__":
    out = summarize(sys.argv[1])
    dest = sys.argv[1].replace("rows.csv", "summary.csv")
    out.to_csv(dest, index=False)
    print(out.to_string(max_rows=200))
    print(f"\nwrote {dest}")
