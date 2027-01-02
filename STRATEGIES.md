# Strategy-of-the-Week Research Queue

Each ISO week focuses on designing, refining, stress-testing, and benchmarking one systematic quantitative strategy under a unified lookahead-free backtest engine.

## Active Week

- **Week 04 (`completed`)**: Hierarchical Risk Parity (HRP) with Macro Volatility Regime Filter
  - [x] Operations Research HRP solver (`quantforge.optimization.hrp`) with correlation-distance clustering (`single`, `complete`, `average`, `ward`), quasi-diagonalization, recursive bisection (`variance` & `semivariance`), box caps, and pure-NumPy analytical Ledoit-Wolf & shrunk-EWMA covariance shrinkage
  - [x] `HierarchicalRiskParityStrategy` (`quantforge.strategies.week04_hrp`) supporting classic López de Prado HRP baseline and refined regime-filtered portfolio construction
  - [x] Causal Macro Volatility & Correlation Stress Regime Filter (`short/long` vol ratio, `high_vol` ceiling, `mean_corr` breakdown) + daily crash-guard (`regime_guard_drop=0.10`) + causal `8%` vol targeting & `-6%` drawdown circuit-breaker
  - [x] Cost sweep, walk-forward OOS validation, linkage/threshold stability grid, 6-seed Monte Carlo, & 4-sleeve `All-Weather` blend
  - [x] Publish Week 04 research tearsheet, SVG chart, & update `LEADERBOARD.md`

## Completed Archive

- **Week 03 (`completed`)**: Time-Series Momentum (Volatility-Targeted Trend Following)
  - [x] `TimeSeriesMomentum` strategy (`quantforge.strategies.week03_tsmom`) supporting baseline MOP sign-trend and refined multi-horizon EWMA vol-normalized trend following
  - [x] Continuous `tanh(z)` trend ensemble `(42, 84, 126)` + hysteresis deadband (`entry=0.25`, `exit=0.10`) + weekly rebalance & trade buffer (`min_weight_change=0.01`)
  - [x] Causal portfolio vol targeting (`target_vol=8%`) & `-6%` drawdown circuit-breaker (`quantforge.risk.controls`)
  - [x] Cost sweep, walk-forward OOS validation, parameter stability grid, 6-seed Monte Carlo, & `CompositeStrategy` W01+W03 / 3-sleeve All-Weather blends
  - [x] Publish Week 03 research tearsheet, SVG chart, & update `LEADERBOARD.md`

- **Week 02 (`completed`)**: Statistical Arbitrage — Cointegrated Pairs Trading (Engle-Granger + z-score entry/exit)
  - [x] Pure NumPy/SciPy two-step Engle-Granger cointegration & MacKinnon finite-sample p-value engine
  - [x] Cointegrated multi-asset market generator (`generate_cointegrated_market`) with OU spreads & decoys
  - [x] Refined pairs trading (252d formation, 42d Z-score, half-life filter, disjoint pairs, persistent `stop_z` cooldown, independent frozen per-pair sizing, & DD brake)
  - [x] Cost sensitivity sweep, walk-forward OOS validation, parameter stability grid, 6-seed Monte Carlo, & `CompositeStrategy` W01+W02 orthogonal blend
  - [x] Extract shared causal risk controls (`quantforge.risk.controls`), reserve open-pair assets before flat slots, & vectorize batched ADF
  - [x] Publish Week 02 research tearsheet, SVG chart, & update `LEADERBOARD.md`

- **Week 01 (`completed`)**: Cross-Sectional Momentum (12-1 / 6-1 skip-month)
  - [x] Baseline long-short rank momentum strategy + unit tests
  - [x] Volatility scaling & drawdown circuit-breaker refinement
  - [x] Transaction-cost & slippage sensitivity sweep
  - [x] Walk-forward out-of-sample validation & parameter stability check
  - [x] Publish Week 01 research tearsheet & update `LEADERBOARD.md`

## Upcoming Queue

- **Week 05 (`queued`)**: Dynamic Hedge-Ratio Mean Reversion (Kalman Filter)
- **Week 06 (`queued`)**: Minimum-Variance Portfolio with Ledoit-Wolf Shrinkage Covariance
- **Week 07 (`queued`)**: Black-Litterman Allocation with Quantitative Momentum Views
- **Week 08 (`queued`)**: Short-Term Liquidity Reversal with Turnover Penalty
- **Week 09 (`queued`)**: Fractional Kelly Criterion Multi-Asset Sizing
- **Week 10 (`queued`)**: Dual Momentum (Relative + Absolute Trend Filter)
- **Week 11 (`queued`)**: Purged Walk-Forward Ridge Signal Combiner (No-Lookahead CV)
- **Week 12 (`queued`)**: Volatility Risk Premium & Regime-Switching Defensive Overlay
- **Week 13 (`queued`)**: Cross-Sectional Low-Volatility Anomaly (Betting Against Beta)
- **Week 14 (`queued`)**: Sector-Neutral Residual Momentum (PCA Factor Neutralization)
- **Week 15 (`queued`)**: Mean-Variance Frontier with L1 Sparsity & Sector Constraints
- **Week 16 (`queued`)**: Multi-Horizon Trend Ensemble with Dynamic Risk Budgeting
