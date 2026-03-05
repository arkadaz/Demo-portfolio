"""
MPT Portfolio Backtest
======================
Maximizes the Sharpe Ratio using Modern Portfolio Theory (MPT),
rebalances monthly, applies a 0.1% transaction fee on each rebalance,
and plots cumulative performance vs. VOO (S&P 500 proxy).
"""

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ── Tickers ──────────────────────────────────────────────────────────────────
PORTFOLIO_TICKERS = [
    # Core & Sector-Specific Equities
    "PPA",   # Industrials (Aerospace & Defense)
    "SMH",   # Semiconductors
    "VGT",   # Information Technology
    "VFH",   # Financials
    "VHT",   # Health Care
    "XLY",   # Consumer Discretionary
    "BRK-B", # Berkshire Hathaway
    "UNH",   # UnitedHealth
    "VDC",   # Consumer Staples
    "VIS",   # Industrials (Broad)
    "VAW",   # Materials
    "XLC",   # Communication Services
    "XLU",   # Utilities
    # International & Global Equities
    "VXUS",  # Total International Stock
    "KXI",   # Global Consumer Staples
    "DXJ",   # WisdomTree Japan Hedged Equity
    # Fixed Income
    "SCHP",  # TIPS
    # Commodities & Real Assets
    "GLD",   # Gold
]

BENCHMARK_TICKER = "VOO"  # S&P 500 proxy
RISK_FREE_TICKER = "^IRX"  # 13-week Treasury Bill rate

ALL_TICKERS = sorted(set(PORTFOLIO_TICKERS + [BENCHMARK_TICKER, RISK_FREE_TICKER]))

# ── Settings ─────────────────────────────────────────────────────────────────
DATA_START_DATE = "2012-01-01"     # fetch data from here (need ~1yr lookback)
BACKTEST_START_DATE = "2013-01-01" # first possible rebalance (after 1yr warm-up)
REBALANCE_FEE = 0.001             # 0.1 % per rebalance (applied to turnover)
MIN_LOOKBACK_DAYS = 252           # ~1 trading year


# ══════════════════════════════════════════════════════════════════════════════
# 1. METRIC HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def annualized_sharpe(returns: pd.Series, rf_daily: pd.Series) -> float:
    """Annualized Sharpe ratio with a time-varying risk-free rate."""
    if returns.std() == 0:
        return 0.0
    rf = rf_daily.reindex(returns.index).ffill().fillna(0)
    excess = returns - rf
    s = (excess.mean() / excess.std()) * np.sqrt(252)
    return float(s) if np.isfinite(s) else 0.0


def total_return(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1)


def annualized_return(returns: pd.Series) -> float:
    tr = total_return(returns)
    n_years = len(returns) / 252
    if n_years <= 0:
        return 0.0
    return float((1 + tr) ** (1 / n_years) - 1)


def max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    return float(dd.min())


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(252))


def calmar_ratio(returns: pd.Series) -> float:
    ar = annualized_return(returns)
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return 0.0
    c = ar / mdd
    return float(c) if np.isfinite(c) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# 2. MPT OPTIMIZATION — Maximize Sharpe Ratio
# ══════════════════════════════════════════════════════════════════════════════

def _neg_sharpe(weights, daily_ret, rf_daily):
    """Negative Sharpe (to minimize)."""
    port_ret = (daily_ret * weights).sum(axis=1)
    return -annualized_sharpe(port_ret, rf_daily)


def optimize_max_sharpe(
    daily_returns: pd.DataFrame,
    rf_daily: pd.Series,
    max_weight: float = 0.20,
    n_starts: int = 8,
) -> np.ndarray | None:
    """
    Find the tangency portfolio (max Sharpe) using SLSQP
    with random restarts.
    """
    n = len(daily_returns.columns)
    bounds = [(0.0, max_weight)] * n
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]

    best, best_val = None, np.inf
    for trial in range(n_starts):
        x0 = np.random.dirichlet(np.ones(n)) if trial else np.full(n, 1.0 / n)
        try:
            res = minimize(
                _neg_sharpe,
                x0,
                args=(daily_returns, rf_daily),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 5000, "ftol": 1e-12},
            )
            if res.success and res.fun < best_val:
                best, best_val = res.x, res.fun
        except Exception:
            continue
    return best


# ══════════════════════════════════════════════════════════════════════════════
# 3. MONTHLY-REBALANCING BACKTEST ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest(
    prices: pd.DataFrame,
    rf_daily: pd.Series,
    fee: float = REBALANCE_FEE,
    rebalance_freq: str = "MS",  # Month-Start
) -> tuple[pd.Series, list[dict]]:
    """
    Walk-forward backtest: on every rebalance date, re-optimize using
    all data up to that point, then hold until the next rebalance date.

    Returns
    -------
    backtest_returns : pd.Series  – daily returns of the strategy
    weight_history   : list[dict] – {date, weights} for each rebalance
    """
    daily_ret = prices.pct_change().dropna()

    # Build rebalance schedule inside the backtest window
    first_valid = prices.index[MIN_LOOKBACK_DAYS]
    rebal_start = max(pd.Timestamp(BACKTEST_START_DATE), first_valid)
    rebal_dates = pd.date_range(rebal_start, daily_ret.index[-1], freq=rebalance_freq)

    backtest_ret = pd.Series(dtype=float)
    weight_history: list[dict] = []
    prev_weights: pd.Series | None = None

    total_rebalances = len(rebal_dates)
    for idx, rdate in enumerate(rebal_dates):
        pct = (idx + 1) / total_rebalances * 100
        sys.stdout.write(
            f"\r  Rebalancing: {idx+1}/{total_rebalances}  ({pct:.0f}%)"
        )
        sys.stdout.flush()

        # ── look-back window (all history up to day before rebalance) ────
        lookback_end = rdate - pd.Timedelta(days=1)
        window_prices = prices.loc[:lookback_end].dropna(axis=1, how="any")
        window_ret = window_prices.pct_change().dropna()

        if len(window_ret) < MIN_LOOKBACK_DAYS or window_ret.shape[1] < 2:
            continue

        rf_window = rf_daily.reindex(window_ret.index).ffill().fillna(0)

        # ── optimise ─────────────────────────────────────────────────────
        raw_w = optimize_max_sharpe(window_ret, rf_window)
        if raw_w is None:
            continue

        new_weights = pd.Series(raw_w, index=window_ret.columns)
        new_weights = new_weights[new_weights > 1e-6]
        new_weights /= new_weights.sum()

        weight_history.append({"date": rdate, "weights": new_weights.copy()})

        # ── holding period ───────────────────────────────────────────────
        next_rdate = (
            rebal_dates[idx + 1] if idx + 1 < len(rebal_dates) else daily_ret.index[-1]
        )

        hold_ret = daily_ret.loc[rdate:next_rdate]
        common = hold_ret.columns.intersection(new_weights.index)
        if len(common) == 0:
            continue

        aligned_w = new_weights[common]
        aligned_w /= aligned_w.sum()

        period_ret = (hold_ret[common] * aligned_w).sum(axis=1)

        # ── apply fee on FIRST DAY of the period (turnover cost) ─────────
        if prev_weights is not None and len(period_ret) > 0:
            # turnover = sum of absolute weight changes
            all_tickers = prev_weights.index.union(aligned_w.index)
            w_old = prev_weights.reindex(all_tickers, fill_value=0)
            w_new = aligned_w.reindex(all_tickers, fill_value=0)
            turnover = (w_old - w_new).abs().sum() / 2  # one-way turnover
            fee_drag = turnover * fee
            period_ret.iloc[0] -= fee_drag

        prev_weights = aligned_w.copy()
        backtest_ret = pd.concat([backtest_ret, period_ret])

    sys.stdout.write("\n")
    # remove duplicate indices (overlap at rebalance-day boundaries)
    backtest_ret = backtest_ret[~backtest_ret.index.duplicated(keep="first")]
    return backtest_ret, weight_history


# ══════════════════════════════════════════════════════════════════════════════
# 4. PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    rf_daily: pd.Series,
    weight_history: list[dict],
):
    """Two-panel figure: cumulative growth + allocation over time."""

    # ── align to common date range ───────────────────────────────────────
    common_start = max(strategy_ret.index[0], benchmark_ret.index[0])
    common_end = min(strategy_ret.index[-1], benchmark_ret.index[-1])
    strat = strategy_ret.loc[common_start:common_end]
    bench = benchmark_ret.loc[common_start:common_end]

    # ── compute metrics ──────────────────────────────────────────────────
    rf_aligned = rf_daily.reindex(strat.index).ffill().fillna(0)

    s_sharpe = annualized_sharpe(strat, rf_aligned)
    s_ret    = annualized_return(strat)
    s_vol    = annualized_volatility(strat)
    s_mdd    = max_drawdown(strat)
    s_calmar = calmar_ratio(strat)
    s_total  = total_return(strat)

    b_sharpe = annualized_sharpe(bench, rf_aligned)
    b_ret    = annualized_return(bench)
    b_vol    = annualized_volatility(bench)
    b_mdd    = max_drawdown(bench)
    b_calmar = calmar_ratio(bench)
    b_total  = total_return(bench)

    # ── cumulative curves ────────────────────────────────────────────────
    cum_strat = (1 + strat).cumprod()
    cum_bench = (1 + bench).cumprod()

    # ── figure ───────────────────────────────────────────────────────────
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 12), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    # ── Panel 1: Cumulative Returns ──────────────────────────────────────
    ax1.plot(
        cum_strat,
        label=(
            f"MPT Max-Sharpe (Monthly Rebal, 0.1% Fee)\n"
            f"  Ann. Ret: {s_ret:.1%}  |  Vol: {s_vol:.1%}  |  Sharpe: {s_sharpe:.2f}\n"
            f"  Max DD: {s_mdd:.1%}  |  Calmar: {s_calmar:.2f}  |  Total: {s_total:.1%}"
        ),
        color="#1f77b4",
        linewidth=2.5,
    )

    ax1.plot(
        cum_bench,
        label=(
            f"S&P 500 (VOO)\n"
            f"  Ann. Ret: {b_ret:.1%}  |  Vol: {b_vol:.1%}  |  Sharpe: {b_sharpe:.2f}\n"
            f"  Max DD: {b_mdd:.1%}  |  Calmar: {b_calmar:.2f}  |  Total: {b_total:.1%}"
        ),
        color="#2ca02c",
        linewidth=2.5,
        linestyle="--",
    )

    ax1.set_title(
        f"MPT Max-Sharpe Portfolio vs S&P 500 (VOO)\n"
        f"{common_start.strftime('%Y-%m-%d')} → {common_end.strftime('%Y-%m-%d')}  |  "
        f"Monthly Rebalance  |  Fee: {REBALANCE_FEE:.1%}",
        fontsize=16,
        fontweight="bold",
    )
    ax1.set_ylabel("Growth of $1 (Log Scale)", fontsize=13)
    ax1.set_yscale("log")
    ax1.legend(fontsize=11, loc="upper left", frameon=True, shadow=True)
    ax1.grid(True, which="both", ls="--", lw=0.5)

    # ── Panel 2: Weight Allocation Over Time (stacked area) ──────────────
    if weight_history:
        dates = [wh["date"] for wh in weight_history]
        all_ticks = sorted(
            set(t for wh in weight_history for t in wh["weights"].index)
        )
        weight_df = pd.DataFrame(index=dates, columns=all_ticks, data=0.0)
        for wh in weight_history:
            for t, w in wh["weights"].items():
                weight_df.loc[wh["date"], t] = w

        # drop tickers that are always 0
        weight_df = weight_df.loc[:, (weight_df > 0.001).any()]

        ax2.stackplot(
            weight_df.index,
            weight_df.T.values,
            labels=weight_df.columns,
            alpha=0.85,
        )
        ax2.set_ylabel("Weight", fontsize=13)
        ax2.set_ylim(0, 1)
        ax2.legend(
            fontsize=8,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            ncol=1,
            frameon=True,
        )

    ax2.set_xlabel("Date", fontsize=13)
    plt.tight_layout()
    plt.savefig(
        r"c:\Code\Finance\Portfolio_balance\mpt_backtest_result.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.show()
    print("Plot saved to mpt_backtest_result.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. LATEST WEIGHTS REPORT
# ══════════════════════════════════════════════════════════════════════════════

def print_latest_weights(weight_history: list[dict]):
    if not weight_history:
        print("No weight history available.")
        return

    latest = weight_history[-1]
    print(f"\n{'═' * 60}")
    print(f"  LATEST PORTFOLIO WEIGHTS  ({latest['date'].strftime('%Y-%m-%d')})")
    print(f"{'═' * 60}")
    comp = latest["weights"].sort_values(ascending=False)
    for ticker, w in comp.items():
        bar = "█" * int(w * 50)
        print(f"  {ticker:<7}  {w:>6.1%}  {bar}")
    print(f"{'═' * 60}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 6. MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        # ── download ─────────────────────────────────────────────────────
        print("Downloading historical data...")
        raw = yf.download(
            ALL_TICKERS,
            start=DATA_START_DATE,
            end=pd.Timestamp.today().floor("D"),
            progress=False,
            group_by="ticker",
        )

        # risk-free rate (13-wk T-Bill, annualised % → daily decimal)
        rf_yield = raw[RISK_FREE_TICKER]["Close"].dropna()
        rf_daily = (rf_yield / 100).ffill() / 252

        # asset prices (portfolio tickers only — no benchmark in opt)
        asset_tickers = [t for t in ALL_TICKERS if t not in (RISK_FREE_TICKER,)]
        prices_all = pd.concat(
            [raw[t]["Close"] for t in asset_tickers], axis=1, keys=asset_tickers
        )
        prices_all.dropna(axis=1, how="all", inplace=True)
        prices_all.ffill(inplace=True)

        # separate benchmark from portfolio universe
        bench_prices = prices_all[[BENCHMARK_TICKER]].copy()
        portfolio_prices = prices_all.drop(
            columns=[BENCHMARK_TICKER], errors="ignore"
        )

        print(
            f"Loaded {len(portfolio_prices.columns)} portfolio tickers + "
            f"benchmark ({BENCHMARK_TICKER})."
        )

        # ── run backtest ─────────────────────────────────────────────────
        print("\nRunning MPT Max-Sharpe monthly rebalancing backtest...")
        strat_ret, wh = run_backtest(portfolio_prices, rf_daily)

        if strat_ret.empty:
            print("ERROR: Backtest produced no returns. Check data availability.")
            sys.exit(1)

        # benchmark daily returns
        bench_ret = bench_prices[BENCHMARK_TICKER].pct_change().dropna()

        # ── report + plot ────────────────────────────────────────────────
        print_latest_weights(wh)
        plot_results(strat_ret, bench_ret, rf_daily, wh)

    except Exception as exc:
        print(f"\nFATAL: {exc}")
        import traceback
        traceback.print_exc()
