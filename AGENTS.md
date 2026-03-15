# AGENTS.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

OmniFusion is a Streamlit-based financial dashboard implementing the **OMNI (Omnidirectional Multi-domain Neural Intelligence) Indicator** — a quantum-classical hybrid market analysis system. It fuses signals across 9 market domains using the "Unified Omega Master Equation" and exposes the results through an interactive single-page dashboard.

## Commands

**Install dependencies (using uv):**
```
uv sync
```

**Run the application:**
```
streamlit run app.py --server.port 5000
```

**Run a debug/validation script:**
```
python debug_omni.py
```

**Run the calibration suite (standalone, not part of the Streamlit app):**
```
python calibration_engine.py
```

There is no formal test suite. `debug_omni.py` and `calibration_engine.py` are the primary tools for verifying calculation correctness.

## Architecture

### Entry Point and State Management

`app.py` is the sole entry point. It initializes every engine once and stores all instances in `st.session_state` to survive Streamlit rerenders. All cross-component wiring happens here; there is no dependency injection elsewhere. When adding a new engine, follow the pattern of the existing session state initialization block at the top of `app.py`.

### The Unified Omega Master Equation

The central mathematical framework is:

```
J_Ω(t) = γ₁∑θ² + γ₂∑η² + γ₃∑KL + sigmoid(∑λᵢ∑wᵢⱼXᵢⱼ) * ⟨quantum⟩ + hinge_loss
```

This is the canonical reference for all parameter naming conventions (`lambda_weights`, `alpha_weights`, `beta_weights`, `gamma_1/2/3`) used across every engine.

### Five Omega Layers

The system is logically organized into 5 layers, each implemented in a dedicated module:

| Layer | Module | Responsibility |
|---|---|---|
| Ω₁ Signal Genesis | `omni_engine.py` | 9-domain feature extraction and sigmoid fusion |
| Ω₂ Kernel Fusion | `quantum_kernel.py` | RBF + Quantum + DAS kernel combination |
| Ω₃ Alpha Prediction | `execution_engine.py` | Hinge-loss-based trade signal generation |
| Ω₄ DAS/Execution | `execution_engine.py` | TIS, EMF, PSF trade command pipeline |
| Ω₅ Bi-level Optimization | `bilevel_optimizer.py` | Nested inner (θ) / outer (λ,α,β) optimization |

### Core Engine Modules

- **`omni_engine.py` (`OMNIEngine`)** — The heart of the system. Computes domain weighted sums across all 9 domains (Price Action, Volume, Fundamentals, Quantitative, Order Flow, Sentiment, Liquidity, ML Predictions, Behavioral), applies sigmoid fusion, and exposes `calculate_omni_score()` and `get_domain_contributions()`.
- **`quantum_kernel.py` (`QuantumKernel`)** — Classical simulation of quantum circuits (Pauli gates, rotation gates, CNOT). Not actual quantum hardware. Uses NumPy/SciPy for matrix operations.
- **`bilevel_optimizer.py` (`BiLevelOptimizer`)** — Implements hypergradient computation via the parameter-shift rule. Wraps `OMNIEngine` and `QuantumKernel`.
- **`self_optimizer.py` (`SelfOrganizingOptimizer`)** — Runs autonomous parameter tuning in a background thread using `scipy.optimize.differential_evolution` and `minimize`. Detects market regime (volatility + trend) to adaptively reweight domains.
- **`advanced_mathematical_engine.py` (`AdvancedMathematicalEngine`)** — Full implementation of the Unified Omega Master Equation including all 4 sub-layers; configured via `MathematicalConfig` dataclass.
- **`advanced_reinforcement_engine.py` (`AdvancedReinforcementEngine`, `QuantumReinforcementAgent`)** — QAOA-style quantum RL with experience replay. Configured via `RLConfig` dataclass.

### Data Layer

- **`live_data_fetcher.py` (`LiveDataFetcher`)** — Fetches OHLCV + technical indicators from yfinance with 60-second in-memory cache. Falls back to `_generate_fallback_data()` (synthetic) on errors. Alpha Vantage key is optional.
- **`data_generator.py` (`DataGenerator`)** — Generates synthetic OHLCV data with RSI, MACD, OBV, VWAP for testing/demo when live data is unavailable.
- **`realtime_stream.py` (`RealTimeStream`, `MultiTickerStream`)** — Background-threaded streaming at a configurable interval (default 100ms). Uses a bounded queue (`maxsize=1000`); drops oldest entries on overflow. Callbacks run in separate daemon threads.

### Prediction and Analytics

- **`predictive_engine.py` (`PredictiveEngine`)** — Scikit-learn ensemble (RandomForest, GradientBoosting, MLP) with feature engineering including fractal dimension and Hurst exponent.
- **`neural_predictor.py` (`NeuralPredictor`)** — Simulated neural architectures (LSTM, Transformer, CNN, Attention) built on NumPy — not actual deep learning frameworks.
- **`advanced_analytics.py` (`AdvancedAnalytics`)** — Portfolio analytics and regime analysis.

### Supporting Modules

- **`omega_derivations.py` (`OmegaMathematicalDerivations`)** — SymPy-based symbolic computation for all 5 Omega layers; generates LaTeX equations for the UI.
- **`utils.py`** — Shared Plotly visualization helpers (`create_gauge_chart`, `create_domain_breakdown`) and `format_number`.
- **`calibration_engine.py` (`OMNICalibrationEngine`)** — Standalone verification harness that instantiates all engines independently and validates mathematical properties (OMNI score range, sigmoid monotonicity, weight sums).

### Key Data Flow

1. `LiveDataFetcher` fetches or `DataGenerator` synthesizes a market DataFrame
2. `app.py:extract_features_from_market_data()` maps the DataFrame to a 9-element feature dict (one per domain)
3. `OMNIEngine.calculate_omni_score()` computes the fused indicator score
4. `QuantumKernel` enhances the signal via quantum expectation values
5. `ExecutionEngine` translates the score into a trade command (order type, size, stops)
6. `SelfOrganizingOptimizer` asynchronously updates λ/α/β weights based on performance
7. All results are rendered in the Streamlit UI via Plotly charts and gauges

## Important Notes

- **No persistent storage**: All data lives in memory. Restarting the app resets all state.
- **Streamlit session state is the single source of truth** for all engine instances. Always access them via `st.session_state.*` rather than instantiating new objects.
- **Background threads** in `SelfOrganizingOptimizer` and `RealTimeStream` are daemon threads; they terminate when the main process exits. Be careful not to trigger multiple calls to `start_stream()` or `start_optimization()` on the same instance.
- **`calibration_engine.py`** imports `matplotlib` and `seaborn` (not in `pyproject.toml` dependencies) — it is intended as a development-only diagnostic tool, not production code.
- All features are normalized to `[-1, 1]` before entering the fusion pipeline; NaN and Inf values are clipped to 0 before scoring.
