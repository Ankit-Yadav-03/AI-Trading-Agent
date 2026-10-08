"""
backtest/stats.py — Bootstrap confidence intervals and performance metrics.
"""
import numpy as np
import pandas as pd

_SEED = 20261003
_CHUNK = 1000


def bootstrap_mean_ci(x: np.ndarray, alpha: float, n_boot: int = 10_000) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling individual trades."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(_SEED)
    means = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        size = min(_CHUNK, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        means[start:start + size] = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    return float(lo), float(hi)


def cluster_bootstrap_mean_ci(
    values: np.ndarray, clusters: np.ndarray, alpha: float, n_boot: int = 10_000
) -> tuple[float, float]:
    """
    Cluster (block) bootstrap of the mean, resampling whole calendar months.
    Respects cross-sectional clustering: trades opened in the same month share
    market conditions and are not independent.
    """
    df = pd.DataFrame({"v": values, "c": clusters})
    g = df.groupby("c")["v"].agg(["sum", "count"])
    if len(g) < 2:
        return float("nan"), float("nan")
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(_SEED + 1)
    pick = rng.integers(0, len(g), size=(n_boot, len(g)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(means, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    return float(lo), float(hi)


def trade_metrics(trades: pd.DataFrame) -> dict:
    """Summary metrics for a signal-level trade set (needs r_net, net_pnl)."""
    n = len(trades)
    if n == 0:
        return {"n": 0, "win_rate": np.nan, "exp_r": np.nan, "exp_inr": np.nan,
                "avg_win_r": np.nan, "avg_loss_r": np.nan, "profit_factor": np.nan}
    r = trades["r_net"]
    wins, losses = r[r > 0], r[r <= 0]
    loss_sum = -losses.sum()
    return {
        "n": n,
        "win_rate": float((r > 0).mean() * 100),
        "exp_r": float(r.mean()),
        "exp_inr": float(trades["net_pnl"].mean()),
        "avg_win_r": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss_r": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / loss_sum) if loss_sum > 0 else float("inf"),
    }


def equity_metrics(curve: pd.Series, capital: float, traded_value: float) -> dict:
    """Drawdown, Sharpe (rf=0), Calmar, CAGR and turnover from a daily equity curve."""
    if len(curve) < 2:
        return {"max_dd": np.nan, "sharpe": np.nan, "calmar": np.nan,
                "cagr": np.nan, "turnover": np.nan, "total_return": np.nan}
    daily = curve.pct_change().dropna()
    dd = curve / curve.cummax() - 1.0
    max_dd = float(dd.min())
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    cagr = float((curve.iloc[-1] / capital) ** (1 / years) - 1) if years > 0 else float("nan")
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else float("nan")
    calmar = cagr / abs(max_dd) if max_dd < 0 else float("inf")
    turnover = traded_value / curve.mean() / years if years > 0 else float("nan")
    return {
        "max_dd": max_dd,
        "sharpe": sharpe,
        "calmar": float(calmar),
        "cagr": cagr,
        "turnover": float(turnover),
        "total_return": float(curve.iloc[-1] / capital - 1),
    }


def window_max_drawdown(curve: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    window = curve[(curve.index >= start) & (curve.index < end)]
    if len(window) < 2:
        return float("nan")
    return float((window / window.cummax() - 1.0).min())
