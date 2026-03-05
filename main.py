import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# --- SETTINGS ---
# The list of tickers provided by the user
# TICKERS = [
#     # Core & Sector-Specific Equities
#     "PPA",  # Industrials (Aerospace & Defense)
#     "SMH",  # Semiconductors
#     "VGT",  # Information Technology
#     "VFH",  # Financials
#     "VHT",  # Health Care
#     "XLY",  # Consumer Discretionary
#     # "BRK-B",
#     # "UNH",
#     "VDC",  # Consumer Staples
#     "VIS",  # Industrials (Broad)
#     "VAW",  # Materials
#     "XLC",  # Communication Services
#     "XLU",  # Utilities Select Sector SPDR Fund
#     # International & Global Equities
#     # "VXUS",
#     "KXI",  # Global Consumer Staples
#     "DXJ",  # WisdomTree Japan Hedged Equity
#     # Fixed Income (Bonds)
#     "SCHP",  # Treasury Inflation-Protected Securities (TIPS)
#     # Commodities & Real Assets
#     "GLD",  # Gold Trust
#     "SPV",
# ]
TICKERS = [
    "XLK",   # Information Technology
    "XLY",   # Consumer Discretionary
    "XLP",   # Consumer Staples
    "XLE",   # Energy
    "XLF",   # Financials
    "XLV",   # Health Care
    "XLI",   # Industrials
    "XLB",   # Materials
    "XLRE",  # Real Estate
    "XLU",   # Utilities
    "XLC",   # Communication Services
    "SMH",   # Semiconductors
    "DXJ",   # WisdomTree Japan Hedged Equity
    "GLD",   # Commodities
    "PPA",   # Industrials (Aerospace & Defense)
]


BENCHMARK = "VOO"
RISK_FREE_TICKER = "^IRX"

ALL_TICKERS = list(set(TICKERS + [BENCHMARK, RISK_FREE_TICKER]))

# Data config
START_DATE = "2013-01-01"
END_DATE = datetime.datetime.today().strftime('%Y-%m-%d')
FEE = 0.001  # 0.1% per trade/rebalance

def download_data(tickers, start, end):
    print(f"Downloading historical data from {start} to {end}...")
    # Using progress=False suppresses yfinance console text
    data = yf.download(tickers, start=start, end=end, progress=False)
    return data['Close']

def get_risk_free_rate(data):
    # IRX is an annualized yield percentage
    rf = data[RISK_FREE_TICKER].ffill().dropna() / 100
    return rf / 252  # Convert to daily

def target_sharpe(weights, returns, rf_rate):
    """Objective function to minimize negative Sharpe."""
    port_return = np.sum(returns.mean() * weights) * 252
    port_vol = np.sqrt(np.dot(weights.T, np.dot(returns.cov() * 252, weights)))
    if port_vol == 0:
        return 1e6
    sharpe = (port_return - rf_rate * 252) / port_vol
    return -sharpe

def optimize_portfolio(returns, rf_rate):
    """
    Given a trailing window of daily returns, optimize portfolio weights 
    to maximize the Sharpe Ratio.
    """
    num_assets = len(returns.columns)
    
    # 0 <= weight <= 0.20  (max 20% per asset)
    bounds = tuple((0, 0.20) for _ in range(num_assets))
    # Sum of weights = 1
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    
    # Initial equal weights
    init_guess = [1.0 / num_assets] * num_assets
    
    result = minimize(
        target_sharpe, 
        init_guess, 
        args=(returns, rf_rate),
        method='SLSQP', 
        bounds=bounds, 
        constraints=constraints
    )
    
    if result.success:
        return result.x
    else:
        return np.array(init_guess)

def main():
    data = download_data(ALL_TICKERS, START_DATE, END_DATE)

    # Calculate individual daily returns
    prices = data[TICKERS].ffill().dropna(how='all')
    returns = prices.pct_change().dropna() 
    
    rf_rates = get_risk_free_rate(data)
    
    bm_prices = data[BENCHMARK].ffill().dropna(how='all')
    bm_returns = bm_prices.pct_change().dropna()

    # Align axes
    common_idx = returns.index.intersection(rf_rates.index).intersection(bm_returns.index)
    returns = returns.loc[common_idx]
    rf_rates = rf_rates.loc[common_idx]
    bm_returns = bm_returns.loc[common_idx]
    
    # Identify month ends for rebalancing
    monthly_idx = returns.resample('ME').last().index
    
    # Trailing period for the optimizer
    LOOKBACK_DAYS = 252 
    
    print("Running backtest (Lump Sum & DCA)...")

    INITIAL_CAPITAL = 10000.0
    DCA_AMOUNT = 100.0
    
    # Tracking Variables
    mpt_ls_val = INITIAL_CAPITAL
    mpt_ls_history = []
    bm_ls_val = INITIAL_CAPITAL
    bm_ls_history = []
    
    mpt_dca_val = 0.0
    mpt_dca_history = []
    bm_dca_val = 0.0
    bm_dca_history = []
    
    dca_invested_history = []
    dca_invested = 0.0
    
    current_weights = pd.Series(0, index=TICKERS)
    last_rebalance_idx = None
    
    valid_dates = []
    historical_weights = []

    for i in range(len(common_idx)):
        date = common_idx[i]
        
        ret = returns.iloc[i]
        bm_ret = bm_returns.iloc[i]

        is_rebalance = False
        if i >= LOOKBACK_DAYS and date in monthly_idx:
            is_rebalance = True
            
        is_first_day_of_month = False
        if i > 0 and common_idx[i].month != common_idx[i-1].month:
            is_first_day_of_month = True
            
        if last_rebalance_idx is None:
            if is_rebalance:
                train_returns = returns.iloc[i-LOOKBACK_DAYS+1 : i+1]
                mean_rf = rf_rates.iloc[i-LOOKBACK_DAYS+1 : i+1].mean()
                
                opt_w = optimize_portfolio(train_returns, mean_rf)
                current_weights = pd.Series(opt_w, index=TICKERS)
                
                # Save initial weights allocation tracking
                weight_record = current_weights.to_dict()
                weight_record['Date'] = date
                historical_weights.append(weight_record)
                
                last_rebalance_idx = i
                
                cost = sum(current_weights) * FEE
                mpt_ls_val *= (1 - cost)
                bm_ls_val *= (1 - FEE) 
                
                mpt_ls_history.append(mpt_ls_val)
                bm_ls_history.append(bm_ls_val)
                
                mpt_dca_history.append(mpt_dca_val)
                bm_dca_history.append(bm_dca_val)
                
                dca_invested_history.append(dca_invested)
                valid_dates.append(date)
        else:
            if is_first_day_of_month:
                dca_invested += DCA_AMOUNT
                net_addition = DCA_AMOUNT * (1 - FEE)
                mpt_dca_val += net_addition
                bm_dca_val += net_addition
                
            # Earn return for the day
            day_return = np.sum(current_weights * ret)
            
            mpt_ls_val *= (1 + day_return)
            mpt_dca_val *= (1 + day_return)
            
            bm_ls_val *= (1 + bm_ret)
            bm_dca_val *= (1 + bm_ret)
            
            # Drift weights
            if day_return > -1:
                current_weights = current_weights * (1 + ret) / (1 + day_return)
            else:
                current_weights = pd.Series(0, index=TICKERS)
            
            # Monthly Rebalance check
            if is_rebalance:
                train_returns = returns.iloc[i-LOOKBACK_DAYS+1 : i+1]
                mean_rf = rf_rates.iloc[i-LOOKBACK_DAYS+1 : i+1].mean()
                
                new_w = optimize_portfolio(train_returns, mean_rf)
                new_weights = pd.Series(new_w, index=TICKERS)
                
                # Save rebalance weights tracking
                weight_record = new_weights.to_dict()
                weight_record['Date'] = date
                historical_weights.append(weight_record)
                
                turnover = np.sum(np.abs(new_weights - current_weights)) / 2
                
                mpt_ls_val -= (turnover * mpt_ls_val * FEE)
                if mpt_dca_val > 0:
                    mpt_dca_val -= (turnover * mpt_dca_val * FEE)
                
                current_weights = new_weights
                
            mpt_ls_history.append(mpt_ls_val)
            bm_ls_history.append(bm_ls_val)
            
            mpt_dca_history.append(mpt_dca_val)
            bm_dca_history.append(bm_dca_val)
            
            dca_invested_history.append(dca_invested)
            valid_dates.append(date)

    if len(mpt_ls_history) == 0:
        print("Not enough data to run backtest. Try an earlier START_DATE or check asset trading histories.")
        return

    # Output history to CSV
    if historical_weights:
        weights_df = pd.DataFrame(historical_weights)
        # Set Date as index, fix formatting
        weights_df.set_index('Date', inplace=True)
        # Round dynamically for nicer CSV reading
        weights_df = weights_df.round(4)
        print(f"\nSaving portfolio weights history ({len(weights_df)} months) to 'historical_portfolio_weights.csv'")
        weights_df.to_csv("historical_portfolio_weights.csv")

    mpt_ls_series = pd.Series(mpt_ls_history, index=valid_dates)
    bm_ls_series = pd.Series(bm_ls_history, index=valid_dates)
    
    mpt_dca_series = pd.Series(mpt_dca_history, index=valid_dates)
    bm_dca_series = pd.Series(bm_dca_history, index=valid_dates)
    
    invested_series = pd.Series(dca_invested_history, index=valid_dates)

    start_date = valid_dates[0]
    
    # Metrics LS
    mpt_ls_daily = mpt_ls_series.pct_change().dropna()
    bm_ls_daily = bm_ls_series.pct_change().dropna()

    final_mpt_ls_ret = (mpt_ls_series.iloc[-1] / INITIAL_CAPITAL) - 1
    final_bm_ls_ret = (bm_ls_series.iloc[-1] / INITIAL_CAPITAL) - 1
    
    yrs = len(mpt_ls_series) / 252.0
    
    mpt_ls_ann = ((final_mpt_ls_ret + 1) ** (1/yrs)) - 1 if yrs > 0 else 0
    bm_ls_ann = ((final_bm_ls_ret + 1) ** (1/yrs)) - 1 if yrs > 0 else 0
    
    mpt_ls_sharpe = np.sqrt(252) * mpt_ls_daily.mean() / mpt_ls_daily.std() if mpt_ls_daily.std() > 0 else 0
    bm_ls_sharpe = np.sqrt(252) * bm_ls_daily.mean() / bm_ls_daily.std() if bm_ls_daily.std() > 0 else 0
    
    def get_max_dd(series):
        roll_max = series.cummax()
        dd = (series - roll_max) / roll_max
        return dd.min()
        
    mpt_ls_dd = get_max_dd(mpt_ls_series)
    bm_ls_dd = get_max_dd(bm_ls_series)
    
    # Metrics DCA
    final_invested = invested_series.iloc[-1]
    final_mpt_dca = mpt_dca_series.iloc[-1]
    final_bm_dca = bm_dca_series.iloc[-1]

    mpt_dca_profit = final_mpt_dca - final_invested
    bm_dca_profit = final_bm_dca - final_invested
    
    mpt_dca_profit_pct = mpt_dca_profit / final_invested if final_invested > 0 else 0
    bm_dca_profit_pct = bm_dca_profit / final_invested if final_invested > 0 else 0

    # DCA Sharpe: exclude cash-injection days to avoid distorted returns
    # A cash injection day is when invested_series increases vs the prior day
    injection_mask = invested_series.diff().fillna(0) == 0
    mpt_dca_no_inj = mpt_dca_series[injection_mask & (mpt_dca_series > 0)]
    bm_dca_no_inj  = bm_dca_series[injection_mask  & (bm_dca_series  > 0)]

    mpt_dca_daily = mpt_dca_no_inj.pct_change().dropna()
    bm_dca_daily  = bm_dca_no_inj.pct_change().dropna()

    mpt_dca_sharpe = np.sqrt(252) * mpt_dca_daily.mean() / mpt_dca_daily.std() if mpt_dca_daily.std() > 0 else 0
    bm_dca_sharpe  = np.sqrt(252) * bm_dca_daily.mean()  / bm_dca_daily.std()  if bm_dca_daily.std()  > 0 else 0

    mpt_dca_dd = get_max_dd(mpt_dca_series[mpt_dca_series > 0])
    bm_dca_dd  = get_max_dd(bm_dca_series[bm_dca_series   > 0])

    print("\n" + "="*80)
    print("BACKTEST RESULTS (Monthly rebalance, 0.1% Fee)")
    print("="*80)
    print(f"Test Period: {start_date.strftime('%Y-%m-%d')} to {valid_dates[-1].strftime('%Y-%m-%d')} ({yrs:.1f} years)")
    print(f"\n[LUMP SUM CASE - Initial: ${INITIAL_CAPITAL:,.2f}]")
    print(f"  {'METRIC':<18} | {'MPT PORTFOLIO':<15} | {'S&P500 BENCHMARK':<15}")
    print("-" * 80)
    print(f"  {'Final Value':<18} | ${mpt_ls_series.iloc[-1]:<14,.2f} | ${bm_ls_series.iloc[-1]:<14,.2f}")
    print(f"  {'Total Return':<18} | {final_mpt_ls_ret*100:<14.2f}% | {final_bm_ls_ret*100:<14.2f}%")
    print(f"  {'Annualized Return':<18} | {mpt_ls_ann*100:<14.2f}% | {bm_ls_ann*100:<14.2f}%")
    print(f"  {'Sharpe Ratio':<18} | {mpt_ls_sharpe:<14.2f}  | {bm_ls_sharpe:<14.2f}")
    print(f"  {'Max Drawdown':<18} | {mpt_ls_dd*100:<14.2f}% | {bm_ls_dd*100:<14.2f}%")
    
    if final_invested > 0:
        print(f"\n[DOLLAR COST AVERAGING CASE - ${DCA_AMOUNT:,.2f}/month]")
        print(f"  Total Invested: ${final_invested:,.2f}")
        print(f"  {'METRIC':<18} | {'MPT PORTFOLIO':<15} | {'S&P500 BENCHMARK':<15}")
        print("-" * 80)
        print(f"  {'Final Value':<18} | ${final_mpt_dca:<14,.2f} | ${final_bm_dca:<14,.2f}")
        print(f"  {'Total Profit':<18} | ${mpt_dca_profit:<14,.2f} | ${bm_dca_profit:<14,.2f}")
        print(f"  {'ROI':<18} | {mpt_dca_profit_pct*100:<14.2f}% | {bm_dca_profit_pct*100:<14.2f}%")
        print(f"  {'Sharpe Ratio*':<18} | {mpt_dca_sharpe:<14.2f}  | {bm_dca_sharpe:<14.2f}")
        print(f"  {'Max Drawdown':<18} | {mpt_dca_dd*100:<14.2f}% | {bm_dca_dd*100:<14.2f}%")
        print(f"  * Sharpe excludes cash-injection days")
    print("="*80)
    
    # Recent weights
    print("\nRecent Portfolio Allocations (>1%):")
    for t, w in current_weights.sort_values(ascending=False).items():
        if w > 0.01:
            print(f"  {t}: {w*100:.1f}%")

    # Plots
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Top Plot: Lump Sum Log Scale
    ax1 = axes[0]
    ax1.plot(mpt_ls_series, label=f"MPT Portfolio (Sharpe: {mpt_ls_sharpe:.2f})", color='#0072B2', linewidth=2)
    ax1.plot(bm_ls_series, label=f"S&P 500 VOO (Sharpe: {bm_ls_sharpe:.2f})", color='black', linestyle='--', linewidth=2)
    ax1.set_title(f"LUMP SUM: ${INITIAL_CAPITAL:,.0f} Initial Investment", fontsize=14, fontweight='bold')
    ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax1.legend(fontsize=12, loc='upper left')
    ax1.set_yscale('log')
    ax1.grid(True, which="both", linestyle='--', alpha=0.7)
    
    # Bottom Plot: DCA Linear Scale
    ax2 = axes[1]
    if final_invested > 0:
        ax2.plot(mpt_dca_series, label=f"MPT DCA (Sharpe: {mpt_dca_sharpe:.2f})", color='#0072B2', linewidth=2)
        ax2.plot(bm_dca_series, label=f"S&P500 DCA (Sharpe: {bm_dca_sharpe:.2f})", color='black', linestyle='--', linewidth=2)
        ax2.plot(invested_series, label=f"Total Invested (${DCA_AMOUNT:,.0f}/mo)", color='gray', linestyle=':', linewidth=2)
        
        # Only show DCA data where invested > 0
        mask = invested_series > 0
        if mask.any():
            ax2.set_xlim(invested_series[mask].index[0], invested_series.index[-1])
            
        ax2.set_title(f"DOLLAR COST AVERAGING: ${DCA_AMOUNT:,.0f} / Month", fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax2.legend(fontsize=12, loc='upper left')
        ax2.grid(True, which="both", linestyle='--', alpha=0.7)
    else:
        ax2.text(0.5, 0.5, "Not enough data for DCA", horizontalalignment='center', verticalalignment='center')

    plt.tight_layout()
    
    print("\nRunning Monte Carlo Simulation (100,000 portfolios)...")
    num_portfolios = 1000000
    np.random.seed(42)  # For reproducibility
    
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    num_assets = len(TICKERS)
    
    mean_rf_full = rf_rates.mean() * 252 
    
    # 1. Find the actual Max Sharpe portfolio using SLSQP
    opt_w = optimize_portfolio(returns, mean_rf_full/252) # Re-use existing objective
    max_sharpe_weights = np.array(opt_w)
    
    # 2. Generate random weights in three tiers for a fuller plot
    tier_1 = int(num_portfolios * 0.3)
    tier_2 = int(num_portfolios * 0.3)
    tier_3 = num_portfolios - tier_1 - tier_2
    
    # Tier 1: standard random portfolios (forms the central mass)
    w1 = np.random.dirichlet(np.ones(num_assets), size=tier_1)
    
    # Tier 2: sparse random portfolios (pushes exactly to the frontier edges)
    w2 = np.random.dirichlet(np.ones(num_assets) * 0.1, size=tier_2)
    
    # Tier 3: heavily clustered around the Max Sharpe portfolio
    # Convex combination: 80% to 100% Max Sharpe weights + 0% to 20% random noise
    alphas = np.random.uniform(0.80, 1.0, size=(tier_3, 1))
    w3_noise = np.random.dirichlet(np.ones(num_assets) * 0.5, size=tier_3)
    w3 = max_sharpe_weights * alphas + w3_noise * (1 - alphas)
    
    # Combine
    random_weights = np.vstack((w1, w2, w3))
    
    # Calculate returns and volatility
    mc_returns = np.dot(random_weights, mean_returns) * 252
    mc_volatility = np.sqrt(np.sum(random_weights * np.dot(random_weights, cov_matrix), axis=1) * 252)
    
    mc_sharpe = (mc_returns - mean_rf_full) / mc_volatility
    max_mc_idx = np.argmax(mc_sharpe)
    
    # Create figure for Efficient Frontier
    fig2 = plt.figure(figsize=(10, 7))
    scatter = plt.scatter(mc_volatility, mc_returns, c=mc_sharpe, cmap='viridis', marker='o', s=10, alpha=0.3)
    plt.colorbar(scatter, label='Sharpe Ratio')
    
    # Calculate the solid line of the Efficient Frontier
    # 1. Sort by return, then find the minimum volatility for each return bucket
    mc_df = pd.DataFrame({'Return': mc_returns, 'Volatility': mc_volatility})
    # Round returns to group them into buckets (e.g., to 2 decimal places)
    mc_df['Return_Bucket'] = mc_df['Return'].round(3)
    frontier_df = mc_df.loc[mc_df.groupby('Return_Bucket')['Volatility'].idxmin()]
    # Filter the frontier to only include the "efficient" part (above the global minimum variance portfolio)
    min_vol_idx = frontier_df['Volatility'].idxmin()
    min_vol_return = frontier_df.loc[min_vol_idx, 'Return']
    efficient_frontier = frontier_df[frontier_df['Return'] >= min_vol_return].sort_values('Volatility')
    
    # 2. Plot the solid efficient frontier line
    plt.plot(efficient_frontier['Volatility'], efficient_frontier['Return'], 'k--', linewidth=2, label='Efficient Frontier Line')
    
    # Mark Max Sharpe Portfolio
    ms_vol = mc_volatility[max_mc_idx]
    ms_ret = mc_returns[max_mc_idx]
    plt.scatter(ms_vol, ms_ret, marker='*', color='red', s=500, edgecolors='black', zorder=5, label=f'Max Sharpe (Sharpe: {mc_sharpe[max_mc_idx]:.2f})')
    
    # --- Capital Market Line (CML): from risk-free rate through Max Sharpe ---
    rf_vol = 0.0
    rf_ret = mean_rf_full
    x_cml = np.linspace(rf_vol, ms_vol * 1.4, 100)
    slope = (ms_ret - rf_ret) / (ms_vol - rf_vol)
    y_cml = rf_ret + slope * x_cml
    plt.plot(x_cml, y_cml, color='orange', linewidth=2, linestyle='-', label='Capital Market Line (CML)')
    plt.scatter(rf_vol, rf_ret, marker='D', color='orange', s=150, edgecolors='black', zorder=5, label=f'Risk-Free Rate ({rf_ret*100:.1f}%)')
    plt.annotate(f'Risk-Free Rate\n{rf_ret*100:.2f}% / yr',
                 xy=(rf_vol, rf_ret),
                 xytext=(12, -20), textcoords='offset points',
                 fontsize=9, fontweight='bold', color='darkorange',
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='orange', alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color='darkorange'))
    
    # --- CML blend labels: mark 20/40/60/80% allocation to Max Sharpe portfolio ---
    for pct in [0.2, 0.4, 0.6, 0.8]:
        blend_vol = rf_vol + pct * (ms_vol - rf_vol)
        blend_ret = rf_ret + pct * (ms_ret - rf_ret)
        plt.scatter(blend_vol, blend_ret, marker='o', color='orange', s=60, edgecolors='black', zorder=6)
        plt.annotate(f'{int(pct*100)}% risky\n{int((1-pct)*100)}% RF',
                     xy=(blend_vol, blend_ret),
                     xytext=(8, 6), textcoords='offset points',
                     fontsize=7.5, color='darkorange',
                     bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
    
    # --- Minimum Variance Portfolio ---
    min_var_idx = np.argmin(mc_volatility)
    plt.scatter(mc_volatility[min_var_idx], mc_returns[min_var_idx], marker='v', color='cyan', s=250, edgecolors='black', zorder=5, label='Min Variance Portfolio')
    
    # Overlay actual MPT Backtest tracking
    mpt_ls_vol = mpt_ls_daily.std() * np.sqrt(252)
    plt.scatter(mpt_ls_vol, mpt_ls_ann, marker='X', color='lime', s=300, edgecolors='black', zorder=5, label='Dynamic MPT Backtest (Actual)')
    
    # Overlay Benchmark Tracking
    bm_ls_vol = bm_ls_daily.std() * np.sqrt(252)
    plt.scatter(bm_ls_vol, bm_ls_ann, marker='s', color='white', s=200, edgecolors='black', zorder=5, label='S&P500 Benchmark')
    
    plt.title(f'Monte Carlo Simulation & Efficient Frontier ({num_portfolios:,} portfolios)', fontsize=14, fontweight='bold')
    plt.xlabel('Annualized Volatility (Risk)', fontsize=12)
    plt.ylabel('Annualized Return', fontsize=12)
    plt.legend(fontsize=12, loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()
