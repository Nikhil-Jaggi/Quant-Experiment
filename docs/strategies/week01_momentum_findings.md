# Week 01 Research Note: Cross-Sectional Momentum vs. S&P-Style Buy-and-Hold

**Strategy**: `week01_cross_sectional_momentum` (126-day lookback, 21-day skip, top-5 long / bottom-5 short, dollar-neutral)  
**Benchmark**: `benchmark_buy_and_hold` (equal-weight S&P-style fully-invested holding)  
**Evaluation Setup**: 20 correlated assets, 756 trading days (3 years, `seed=42`), strict 1-bar execution lag, 5 bps commission + 2 bps slippage.

---

## 1. Headline Results

| Metric | S&P-Style Buy & Hold | Week 01 Momentum (Baseline) | Delta / Takeaway |
| :--- | ---: | ---: | :--- |
| **CAGR** | -3.73% | **+0.04%** | **+377 bps/yr** outperformance |
| **Annualized Volatility** | 13.95% | **5.28%** | **62% lower** volatility |
| **Sharpe Ratio** | -0.203 | **+0.034** | Positive risk-adjusted return |
| **Sortino Ratio** | -0.206 | **+0.029** | Superior downside efficiency |
| **Max Drawdown** | -26.08% | **-8.42%** | **68% shallower** drawdown |
| **Daily 95% VaR / CVaR** | -1.50% / -1.75% | **-0.58% / -0.77%** | Tail risk cut by more than half |
| **Annual Turnover** | 0.33x | 32.60x | Primary cost drag to optimize next |
| **Market Beta / Correlation** | 1.000 / 1.000 | **-0.011 / -0.026** | True market-neutral profile |

---

## 2. Key Quantitative Findings

1. **Downside Protection & True Market Neutrality**:  
   During a choppy / negative equity regime where passive buy-and-hold lost `-3.73%/yr` with a `-26.08%` peak-to-trough drawdown, the dollar-neutral cross-sectional momentum portfolio preserved capital (`+0.04%` CAGR) and capped drawdown at `-8.42%` with near-zero market beta (`-0.011`) and correlation (`-0.026`).
2. **Tail-Risk Compression**:  
   Daily 95% Conditional Value-at-Risk (CVaR) dropped from `-1.75%` (Buy-and-Hold) to `-0.77%` (Momentum), confirming that pairing long winners with short laggards hedges common market shocks effectively.
3. **Turnover Is the Main Bottleneck**:  
   Because the baseline rebalances *every day* whenever boundary asset ranks flip, annualized turnover hits **32.60x/yr**. At 7 bps total round-trip friction (5 bps cost + 2 bps slippage), transaction costs consume roughly **2.28%/yr** of gross alpha.

---

## 3. Next Refinements (Week 01 Roadmap)

- **Rebalance Cadence & Rank-Buffer Hysteresis**: Move from daily rebalancing to weekly/monthly rebalancing (or require rank-band hysteresis) to cut turnover from ~32.6x down to ~4–8x and recapture cost drag.
- **Inverse-Volatility Position Sizing**: Weight selected legs inversely by 20-day realized volatility to stabilize risk contribution across assets.
- **Multi-Regime Validation**: Benchmark across bull, bear, and high-volatility synthetic regimes plus walk-forward out-of-sample splits.
