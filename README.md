# Eigen-Edge
1. Objective
Building a lean (simple), functional v1 Python prototype called eigen-edge that uses linear algebra, probability calibration, and risk sizing to turn model edge and market uncertainty into disciplined bet/position sizes across both financial markets and sports betting.
2. Core Goals
	End-to-End v1 First: Clean, working pipeline running on sample/historical finance and betting datasets before adding complex features.
	Linear Algebra Drives Capital: Connect covariance structure, eigen decomposition, condition numbers, and subspace projection directly to stake/position sizing, not just chart plots or accuracy scores.
	Honest Benchmark Comparison: Compare flat sizing, standard fractional Kelly, and eigen-edge sizing on return, drawdown, and calibration out of sample.
	Shared Engine, Two Datasets: Keep the core math and sizing logic unified while running finance and sports betting separately so each domain stays clear and leak-free.
3. Skills & Knowledge Applied
From Your Linear Algebra Study (Imperial College London)
	Vectors, Inner Products & Norms: Representing market/match states as feature vectors and measuring magnitudes and alignments.
	Matrices, Transposition & Conditioning: Building covariance/design matrices and tracking condition numbers to spot numerical instability or noisy regimes.
	Eigenvalues & Eigenvectors: Decomposing covariance matrices into principal directions (eigenmodes) and variance weights to see where risk concentrates.
	Orthogonal Projections & Subspaces (Slice of A): Projecting signals/prices onto feature subspaces and measuring orthogonal residuals as a secondary diagnostic feature.
Broader Quant, ML & Engineering Skills
	Probability & Calibration: Converting odds/prices into implied probabilities, calibrating model probabilities, and checking calibration quality.
	Risk & Position Sizing: Translating estimated edge and uncertainty penalties into bounded fractional Kelly stakes with drawdown guardrails.
	Python & Workflow Discipline: Building modular scripts with NumPy/pandas, enforcing strict walk-forward (shift (1)) timing with zero data leakage, and pairing with trading background.
4. v1 Scope & Build Sequence
Minimal File Layout (eigen-edge/)
	src/implied.py — Market-implied probabilities from prices or odds.
	src/linalg_core.py — Centring, regularised covariance, eigen decomposition, condition number, and subspace projection/residual.
	src/sizing.py — Model edge, eigen-uncertainty multiplier, and capped fractional Kelly sizing.
	src/backtest.py — Walk-forward evaluation comparing sizing rules.
	main.py — End-to-end runner for finance and betting test runs.

Step-by-Step Order:
	Market Baseline (src/market_probabilities.py): Convert raw odds or price/market baselines into clean benchmark probabilities.
	Linear Algebra & Uncertainty (src/eigen_uncertainty.py): Compute centred covariance, condition number, eigenmodes, subspace projection residual, and a simple uncertainty score.
	ML & Calibration (src/probability_model.py): Fit/predict outcome probabilities on past data only, apply calibration, and check Brier score.
	Bet Sizer (src/bet_sizer.py): Combine calibrated probability edge with the eigen-uncertainty penalty inside a capped fractional Kelly rule.
	Walk-Forward Loop & Runner (src/walk_forward_backtest.py & run_v1.py): Run end-to-end on small test datasets, verify outputs, and compare flat vs. Kelly vs. eigen-edge before expanding.

1. Exact v1 Default Hyperparameters (config / EigenEdgeConfig)
Parameter	Symbol	v1 Default	Role & Guardrail
Warm-up window	W	20	Minimum past rows required before fitting covariance or probability models (stake = 0 for t<W)
Covariance shrinkage	α	0.20	Blends sample covariance toward diagonal variance: Σ=(1-α) Σ_"raw" +α diag⁡(Σ_"raw"  )
Eigenvalue floor	ϵ	1e-8	Clamps λ_k=max⁡(λ_k,ϵ) to prevent division by zero on collinear features
Energy weight	β_1	0.50	Scales normalized eigen-projection energy E_("eigen" ,t)/d inside u_t
Conditioning weight	β_2	0.15	Scales log condition number ln⁡(κ_t ) inside u_t
Uncertainty bounds	[u_min,u_max ]	[1.0, 3.0]	Ensures u_t never inflates stakes (u_t≥1.0) and caps penalty at 1/3 (u_t≤3.0)
Fractional Kelly multiplier	c	0.25	Baseline quarter-Kelly fraction before dividing by u_t
Maximum stake cap	f_max	0.05	Hard ceiling of 5% of current bankroll per bet/trade
Flat baseline stake	f_"flat" 	0.02	Fixed 2% benchmark stake (placed only when p ̂_("cal" ,t)>p_("mkt" ,t))
Initial bankroll	B_0	1000.0	Starting capital for walk-forward equity curves
Bankroll floor	B_min	1e-3	Prevents exact 0.0 division in return and drawdown math
Probability clipping	[p_min,p_max ]	[1e-4, 1 - 1e-4]	Keeps log-odds / logit transforms finite in calibration

