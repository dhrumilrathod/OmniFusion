import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sympy as sp
from datetime import datetime, timedelta
import time

from omni_engine import OMNIEngine
from quantum_kernel import QuantumKernel
from data_generator import DataGenerator
from utils import format_number, create_gauge_chart, create_domain_breakdown
from bilevel_optimizer import BiLevelOptimizer
from omega_derivations import OmegaMathematicalDerivations
from execution_engine import ExecutionEngine, MarketConditions, RiskParameters, ExecutionThresholds

# Configure page
st.set_page_config(
    page_title="OMNI Indicator Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'omni_engine' not in st.session_state:
    st.session_state.omni_engine = OMNIEngine()
if 'quantum_kernel' not in st.session_state:
    st.session_state.quantum_kernel = QuantumKernel()
if 'data_generator' not in st.session_state:
    st.session_state.data_generator = DataGenerator()
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = st.session_state.data_generator.generate_historical_data(1000)
if 'execution_engine' not in st.session_state:
    st.session_state.execution_engine = ExecutionEngine()
if 'omega_derivations' not in st.session_state:
    st.session_state.omega_derivations = OmegaMathematicalDerivations()

def main():
    # Header
    st.title("🧠 OMNI Indicator Dashboard")
    st.markdown("### Quantum-Classical Hybrid Financial Intelligence System")
    
    # Sidebar controls
    with st.sidebar:
        st.header("Control Panel")
        
        # Lambda weights for 9 domains
        st.subheader("Domain Weights (λ)")
        domain_names = [
            "Price Action", "Volume", "Fundamentals", "Quantitative",
            "Order Flow", "Sentiment", "Liquidity", "ML Predictions", "Behavioral"
        ]
        
        lambda_weights = {}
        for i, domain in enumerate(domain_names):
            lambda_weights[f'lambda_{i+1}'] = st.slider(
                f"λ{i+1} - {domain}",
                min_value=0.0,
                max_value=2.0,
                value=1.0,
                step=0.1,
                key=f"lambda_{i+1}"
            )
        
        st.subheader("Alpha Weights (α)")
        alpha_weights = {}
        for i in range(1, 6):
            alpha_weights[f'alpha_{i}'] = st.slider(
                f"α{i} - Kernel Component {i}",
                min_value=0.0,
                max_value=2.0,
                value=1.0,
                step=0.1,
                key=f"alpha_{i}"
            )
        
        st.subheader("Beta Weights (β)")
        beta_weights = {}
        beta_names = ["EWMA", "Mean", "Median", "Mode", "Range"]
        for i, name in enumerate(beta_names):
            beta_weights[f'beta_{i+1}'] = st.slider(
                f"β{i+1} - {name}",
                min_value=0.0,
                max_value=2.0,
                value=1.0,
                step=0.1,
                key=f"beta_{i+1}"
            )
        
        # Regularization parameters
        st.subheader("Regularization")
        gamma_1 = st.slider("γ1 - Model Regularization", 0.0, 1.0, 0.01, 0.001)
        gamma_2 = st.slider("γ2 - Weight Regularization", 0.0, 1.0, 0.01, 0.001)
        gamma_3 = st.slider("γ3 - KL Divergence", 0.0, 1.0, 0.01, 0.001)
        
        # Real-time toggle
        real_time = st.checkbox("Real-time Updates", value=False)
        
        # Update button
        if st.button("Update Parameters") or real_time:
            st.session_state.omni_engine.update_parameters(
                lambda_weights=lambda_weights,
                alpha_weights=alpha_weights,
                beta_weights=beta_weights,
                gamma_1=gamma_1,
                gamma_2=gamma_2,
                gamma_3=gamma_3
            )
    
    # Main dashboard tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🎯 OMNI Score", 
        "📊 Domain Analysis", 
        "⚛️ Quantum Kernel", 
        "📈 Backtesting", 
        "🔬 Mathematical Model",
        "🔱 Bi-Level Optimization",
        "⚔️ Execution Engine"
    ])
    
    with tab1:
        show_omni_score_tab()
    
    with tab2:
        show_domain_analysis_tab()
    
    with tab3:
        show_quantum_kernel_tab()
    
    with tab4:
        show_backtesting_tab()
    
    with tab5:
        show_mathematical_model_tab()
    
    with tab6:
        show_bilevel_optimization_tab()
    
    with tab7:
        show_execution_engine_tab()
    
    # Auto-refresh for real-time mode
    if real_time:
        time.sleep(1)
        st.rerun()

def show_omni_score_tab():
    """Display current OMNI score and key metrics"""
    
    # Get current data point
    current_data = st.session_state.data_generator.generate_current_data()
    
    # Calculate OMNI score
    omni_score = st.session_state.omni_engine.calculate_omni_score(current_data)
    
    # Create metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="OMNI Score",
            value=f"{omni_score:.4f}",
            delta=f"{np.random.uniform(-0.01, 0.01):.4f}"
        )
    
    with col2:
        signal_strength = "STRONG BUY" if omni_score > 0.7 else "BUY" if omni_score > 0.6 else "NEUTRAL" if omni_score > 0.4 else "SELL" if omni_score > 0.3 else "STRONG SELL"
        st.metric(
            label="Signal",
            value=signal_strength,
            delta="Confidence: 85%"
        )
    
    with col3:
        quantum_component = st.session_state.quantum_kernel.calculate_quantum_expectation(current_data)
        st.metric(
            label="Quantum Component",
            value=f"{quantum_component:.4f}",
            delta=f"{np.random.uniform(-0.005, 0.005):.4f}"
        )
    
    with col4:
        volatility = np.std(st.session_state.historical_data['price'].tail(20))
        st.metric(
            label="Volatility (20p)",
            value=f"{volatility:.2f}%",
            delta=f"{np.random.uniform(-0.5, 0.5):.2f}%"
        )
    
    # OMNI Score Gauge
    col1, col2 = st.columns([1, 1])
    
    with col1:
        gauge_fig = create_gauge_chart(omni_score, "OMNI Score")
        st.plotly_chart(gauge_fig, use_container_width=True)
    
    with col2:
        # Historical OMNI scores
        hist_scores = [st.session_state.omni_engine.calculate_omni_score(
            st.session_state.historical_data.iloc[i]) for i in range(-50, 0)]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=hist_scores,
            mode='lines+markers',
            name='OMNI Score',
            line=dict(color='#1f77b4', width=2)
        ))
        fig.update_layout(
            title="OMNI Score History (Last 50 Points)",
            yaxis_title="OMNI Score",
            xaxis_title="Time Steps",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Real-time component breakdown
    st.subheader("Component Breakdown")
    domain_values = st.session_state.omni_engine.get_domain_contributions(current_data)
    
    breakdown_fig = create_domain_breakdown(domain_values)
    st.plotly_chart(breakdown_fig, use_container_width=True)

def show_domain_analysis_tab():
    """Detailed analysis of the 9 intelligence domains"""
    
    st.subheader("Intelligence Domain Analysis")
    
    current_data = st.session_state.data_generator.generate_current_data()
    domain_contributions = st.session_state.omni_engine.get_domain_contributions(current_data)
    
    # Domain heatmap
    domain_matrix = np.array(list(domain_contributions.values())).reshape(3, 3)
    domain_names = [
        "Price Action", "Volume", "Fundamentals",
        "Quantitative", "Order Flow", "Sentiment", 
        "Liquidity", "ML Predictions", "Behavioral"
    ]
    
    fig = px.imshow(
        domain_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdYlBu_r",
        title="Domain Contribution Heatmap"
    )
    
    # Update axis labels
    fig.update_xaxes(
        tickmode='array',
        tickvals=[0, 1, 2],
        ticktext=['Col 1', 'Col 2', 'Col 3']
    )
    fig.update_yaxes(
        tickmode='array',
        tickvals=[0, 1, 2],
        ticktext=['Row 1', 'Row 2', 'Row 3']
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Individual domain analysis
    col1, col2 = st.columns(2)
    
    with col1:
        # Top contributing domains
        sorted_domains = sorted(domain_contributions.items(), key=lambda x: x[1], reverse=True)
        
        fig = go.Figure(go.Bar(
            x=[x[1] for x in sorted_domains],
            y=[f"Domain {i+1}" for i in range(len(sorted_domains))],
            orientation='h',
            marker_color='lightblue'
        ))
        fig.update_layout(
            title="Domain Contributions (Ranked)",
            xaxis_title="Contribution Value",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Domain correlations
        correlation_matrix = np.random.uniform(0.3, 0.9, (9, 9))
        np.fill_diagonal(correlation_matrix, 1.0)
        
        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Inter-Domain Correlations"
        )
        st.plotly_chart(fig, use_container_width=True)

def show_quantum_kernel_tab():
    """Quantum kernel analysis and visualization"""
    
    st.subheader("Quantum Kernel Analysis")
    
    current_data = st.session_state.data_generator.generate_current_data()
    
    # Quantum kernel matrix
    kernel_matrix = st.session_state.quantum_kernel.compute_kernel_matrix(
        st.session_state.historical_data.tail(20))
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.imshow(
            kernel_matrix,
            color_continuous_scale="Viridis",
            title="Quantum Kernel Matrix K_q(x_i, x_j)"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Quantum expectation values
        expectations = st.session_state.quantum_kernel.get_expectation_values(current_data)
        
        fig = go.Figure(go.Bar(
            x=list(expectations.keys()),
            y=list(expectations.values()),
            marker_color='purple'
        ))
        fig.update_layout(
            title="Quantum Observable Expectations ⟨Z_k⟩",
            xaxis_title="Observable",
            yaxis_title="Expectation Value"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Parameter-shift rule visualization
    st.subheader("Parameter-Shift Rule Gradients")
    
    gradients = st.session_state.quantum_kernel.compute_parameter_gradients(current_data)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(gradients))),
        y=gradients,
        mode='lines+markers',
        name='∂K_q/∂θ_k',
        line=dict(color='red', width=2)
    ))
    fig.update_layout(
        title="Quantum Kernel Gradients (Parameter-Shift Rule)",
        xaxis_title="Parameter Index k",
        yaxis_title="Gradient Value"
    )
    st.plotly_chart(fig, use_container_width=True)

def show_backtesting_tab():
    """Backtesting and performance analysis"""
    
    st.subheader("Backtesting Results")
    
    # Generate backtest results
    backtest_results = st.session_state.omni_engine.run_backtest(
        st.session_state.historical_data)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Return", f"{backtest_results['total_return']:.2f}%")
    
    with col2:
        st.metric("Sharpe Ratio", f"{backtest_results['sharpe_ratio']:.2f}")
    
    with col3:
        st.metric("Max Drawdown", f"{backtest_results['max_drawdown']:.2f}%")
    
    with col4:
        st.metric("Win Rate", f"{backtest_results['win_rate']:.1f}%")
    
    # Equity curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=backtest_results['dates'],
        y=backtest_results['equity_curve'],
        mode='lines',
        name='OMNI Strategy',
        line=dict(color='green', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=backtest_results['dates'],
        y=backtest_results['benchmark'],
        mode='lines',
        name='Benchmark',
        line=dict(color='gray', width=1, dash='dash')
    ))
    fig.update_layout(
        title="Equity Curve Comparison",
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Trade analysis
    col1, col2 = st.columns(2)
    
    with col1:
        # Trade distribution
        fig = go.Figure(data=[
            go.Histogram(x=backtest_results['trade_returns'], nbinsx=30)
        ])
        fig.update_layout(
            title="Trade Return Distribution",
            xaxis_title="Return (%)",
            yaxis_title="Frequency"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Rolling metrics
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Rolling Sharpe Ratio', 'Rolling Volatility')
        )
        
        fig.add_trace(
            go.Scatter(
                x=backtest_results['dates'],
                y=backtest_results['rolling_sharpe'],
                name='Rolling Sharpe'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=backtest_results['dates'],
                y=backtest_results['rolling_volatility'],
                name='Rolling Volatility'
            ),
            row=2, col=1
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def show_mathematical_model_tab():
    """Display the mathematical formulation"""
    
    st.subheader("OMNI Mathematical Model")
    
    # LaTeX formulation
    st.markdown("### Complete Omega Objective Function")
    
    omega_latex = r"""
    J_\Omega(t) = \gamma_1 \sum_{l=1}^{L} \sum_{i=1}^{d_l} \theta_{l,i}^2 + \gamma_2 \left(
    \sum_{j=1}^{p} \eta_j^2 +
    \sum_{j=1}^{q} \theta_{q,j}^2 +
    \sum_{k=1}^{5} \alpha_k^2 +
    \sum_{k=1}^{5} \beta_k^2 +
    \sum_{i=1}^{9} \lambda_i^2
    \right)
    """
    
    st.latex(omega_latex)
    
    omni_latex = r"""
    + \left[
    \frac{1}{1 + e^{-
    \left(
    \sum_{i=1}^{9} \lambda_i
    \sum_{j=1}^{n_i} w_{ij} \cdot X_{ij}(t)
    \right)
    }}
    \right]
    \cdot
    \sum_{k=1}^{n}
    w_k \cdot
    \langle 0|^{\otimes n} U^\dagger(\theta_q) Z_k U(\theta_q) |0\rangle^{\otimes n}
    """
    
    st.latex(omni_latex)
    
    # Component explanations
    st.markdown("### Component Breakdown")
    
    components = {
        "OMNI Indicator": r"\text{OMNI}_t = \frac{1}{1 + \exp\left( -\sum_{i=1}^{9} \lambda_i \cdot \sum_{j=1}^{n_i} w_{ij} \cdot X_{ij}(t) \right)}",
        "Quantum Kernel": r"K_q(x_i, x_j) = \left| \langle 0 | U^\dagger_{\phi_q}(x_i) U_{\phi_q}(x_j) | 0 \rangle \right|^2",
        "Parameter-Shift Rule": r"\frac{\partial K_q(x_i, x_j)}{\partial \theta_k} = 2 \cdot \Re\left\{ \left( \langle 0 | U^+_k | 0 \rangle - \langle 0 | U^-_k | 0 \rangle \right) \cdot \bar{k}_{ij} \right\}",
        "DAS Compression": r"\alpha_3 \cdot \left( \beta_1 \cdot \text{EWMA}_t + \beta_2 \cdot \text{Mean}_t + \beta_3 \cdot \text{Median}_t + \beta_4 \cdot \text{Mode}_t + \beta_5 \cdot \text{Range}_t \right)"
    }
    
    for name, formula in components.items():
        with st.expander(f"📎 {name}"):
            st.latex(formula)
            if name == "OMNI Indicator":
                st.write("The core sigmoid activation function that fuses all 9 intelligence domains into a single score.")
            elif name == "Quantum Kernel":
                st.write("Quantum interference-based similarity measure between data points.")
            elif name == "Parameter-Shift Rule":
                st.write("Quantum gradient computation method for parameter optimization.")
            elif name == "DAS Compression":
                st.write("Dynamic Auxiliary Statistics for signal smoothing and noise reduction.")
    
    # Parameter display
    st.markdown("### Current Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Lambda Weights (λ)**")
        params = st.session_state.omni_engine.get_parameters()
        for key, value in params['lambda_weights'].items():
            st.write(f"{key}: {value:.3f}")
    
    with col2:
        st.markdown("**Alpha Weights (α)**")
        for key, value in params['alpha_weights'].items():
            st.write(f"{key}: {value:.3f}")
    
    with col3:
        st.markdown("**Beta Weights (β)**")
        for key, value in params['beta_weights'].items():
            st.write(f"{key}: {value:.3f}")

def show_bilevel_optimization_tab():
    """Bi-Level Optimization Engine (Ω₅) - Dynamic parameter optimization"""
    
    st.header("🔱 Bi-Level Optimization Engine (Ω₅)")
    st.markdown("### Nested optimization with hypergradient flows")
    
    # Initialize session state for optimization
    if 'bilevel_optimizer' not in st.session_state:
        st.session_state.bilevel_optimizer = BiLevelOptimizer(
            st.session_state.omni_engine,
            st.session_state.quantum_kernel
        )
    
    if 'optimization_results' not in st.session_state:
        st.session_state.optimization_results = None
    
    # Mathematical foundation display
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Mathematical Framework")
        
        # Inner optimization equation
        st.markdown("**Inner Loop (Lower-level problem):**")
        st.latex(r"\theta^*(\lambda) = \arg\min_{\theta} \mathcal{L}_{\text{train}}(\theta, \lambda)")
        
        # Outer optimization equation
        st.markdown("**Outer Loop (Upper-level problem):**")
        st.latex(r"\min_{\lambda} \; \mathcal{L}_{\text{val}}(\theta^*(\lambda), \lambda) + \Omega(\theta^*(\lambda), \lambda)")
        
        # Hypergradient equation
        st.markdown("**Hypergradient Derivation:**")
        st.latex(r"""
        \frac{d \mathcal{L}_{\text{val}}}{d \lambda} = \frac{\partial \mathcal{L}_{\text{val}}}{\partial \lambda} - 
        \frac{\partial \mathcal{L}_{\text{val}}}{\partial \theta} \cdot 
        \left( \nabla_{\theta\theta}^2 \mathcal{L}_{\text{train}} \right)^{-1} \cdot 
        \nabla_{\theta\lambda}^2 \mathcal{L}_{\text{train}}
        """)
    
    with col2:
        st.markdown("### Optimization Controls")
        
        # Dataset split
        train_split = st.slider("Training Split", 0.5, 0.9, 0.7, 0.05)
        val_split = 1.0 - train_split
        
        # Optimization parameters
        inner_lr = st.number_input("Inner Learning Rate", 0.001, 0.1, 0.01, 0.001, format="%.3f")
        outer_lr = st.number_input("Outer Learning Rate", 0.0001, 0.01, 0.001, 0.0001, format="%.4f")
        
        max_iterations = st.slider("Max Outer Iterations", 10, 100, 30, 5)
        
        # Update optimizer config
        st.session_state.bilevel_optimizer.config.update({
            'inner_lr': inner_lr,
            'outer_lr': outer_lr,
            'outer_max_iter': max_iterations
        })
    
    # Data preparation
    st.markdown("### Data Preparation")
    
    # Generate synthetic training data for demonstration
    n_samples = st.slider("Number of Training Samples", 100, 1000, 500, 50)
    
    if st.button("Generate Training Data", type="primary"):
        # Create training dataset
        np.random.seed(42)  # For reproducibility
        
        # Generate feature matrix
        X_data = np.random.randn(n_samples, 9)  # 9 features for 9 domains
        
        # Generate labels based on OMNI scores (simulate realistic relationship)
        y_data = []
        for i in range(n_samples):
            feature_dict = {f'feature_{j}': X_data[i, j] for j in range(9)}
            omni_score = st.session_state.omni_engine.calculate_omni_score(feature_dict)
            # Add noise and convert to binary labels
            y_data.append(1 if omni_score + np.random.normal(0, 0.1) > 0.5 else 0)
        
        y_data = np.array(y_data)
        
        # Train/validation split
        split_idx = int(n_samples * train_split)
        X_train, X_val = X_data[:split_idx], X_data[split_idx:]
        y_train, y_val = y_data[:split_idx], y_data[split_idx:]
        
        st.session_state.training_data = {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val
        }
        
        st.success(f"Generated {n_samples} samples: {len(X_train)} training, {len(X_val)} validation")
        
        # Display data statistics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Training Samples", len(X_train))
            st.metric("Training Positive %", f"{np.mean(y_train)*100:.1f}%")
        
        with col2:
            st.metric("Validation Samples", len(X_val))
            st.metric("Validation Positive %", f"{np.mean(y_val)*100:.1f}%")
        
        with col3:
            st.metric("Feature Dimensions", X_data.shape[1])
            st.metric("Feature Mean", f"{np.mean(X_data):.3f}")
    
    # Optimization execution
    if 'training_data' in st.session_state:
        st.markdown("### Run Bi-Level Optimization")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if st.button("🚀 Start Optimization", type="primary"):
                with st.spinner("Running bi-level optimization..."):
                    try:
                        # Execute optimization
                        results = st.session_state.bilevel_optimizer.optimize(
                            st.session_state.training_data['X_train'],
                            st.session_state.training_data['y_train'],
                            st.session_state.training_data['X_val'],
                            st.session_state.training_data['y_val']
                        )
                        
                        st.session_state.optimization_results = results
                        st.success("Optimization completed successfully!")
                        
                    except Exception as e:
                        st.error(f"Optimization failed: {str(e)}")
                        st.exception(e)
        
        with col2:
            if st.button("Reset Optimization"):
                if 'optimization_results' in st.session_state:
                    del st.session_state.optimization_results
                st.success("Optimization reset!")
    
    # Results display
    if st.session_state.optimization_results:
        st.markdown("### Optimization Results")
        
        results = st.session_state.optimization_results
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Final Loss", f"{results['final_loss']:.6f}")
        
        with col2:
            st.metric("Iterations", len(results['convergence_history']['outer_losses']))
        
        with col3:
            st.metric("Convergence", "Yes" if results['convergence_history']['total_outer_iterations'] < max_iterations else "No")
        
        with col4:
            improvement = (results['convergence_history']['outer_losses'][0] - results['final_loss']) / results['convergence_history']['outer_losses'][0] * 100
            st.metric("Improvement", f"{improvement:.2f}%")
        
        # Convergence plot
        st.markdown("### Convergence Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Loss convergence
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=results['convergence_history']['outer_losses'],
                mode='lines+markers',
                name='Outer Loss',
                line=dict(color='#1f77b4', width=2)
            ))
            fig.update_layout(
                title="Loss Convergence",
                xaxis_title="Iteration",
                yaxis_title="Loss Value",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Lambda weights evolution
            if results['convergence_history']['lambda_history']:
                lambda_history = np.array(results['convergence_history']['lambda_history'])
                
                fig = go.Figure()
                for i in range(min(9, lambda_history.shape[1])):
                    fig.add_trace(go.Scatter(
                        y=lambda_history[:, i],
                        mode='lines',
                        name=f'λ_{i+1}',
                        opacity=0.7
                    ))
                
                fig.update_layout(
                    title="Lambda Weights Evolution",
                    xaxis_title="Iteration",
                    yaxis_title="Weight Value",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Optimized parameters
        st.markdown("### Optimized Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Final Lambda Weights:**")
            for i, weight in enumerate(results['optimal_lambda']):
                st.write(f"λ_{i+1}: {weight:.4f}")
        
        with col2:
            st.markdown("**Mathematical Derivatives:**")
            if results['convergence_history']['gradients']:
                final_gradients = results['convergence_history']['gradients'][-1]
                for i, grad in enumerate(final_gradients[:5]):  # Show first 5 gradients
                    st.write(f"∂L/∂λ_{i+1}: {grad:.6f}")
        
        # Update OMNI engine with optimized parameters
        if st.button("Apply Optimized Parameters", type="secondary"):
            st.session_state.omni_engine.update_parameters(lambda_weights=results['lambda_dict'])
            st.success("Parameters applied to OMNI engine!")
    
    else:
        st.info("Generate training data and run optimization to see results.")

def show_execution_engine_tab():
    """Ω₄: Execution-Aware Trade Function - Real-world trade execution"""
    
    st.header("⚔️ Execution-Aware Trade Function (Ω₄)")
    st.markdown("### Convert alpha predictions into executable trading commands")
    
    # Mathematical framework display
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Mathematical Framework")
        
        # Trade Intensity Signal
        st.markdown("**Trade Intensity Signal (TIS):**")
        st.latex(r"\rho_i = \sigma(\hat{y}_i \cdot \text{OMNI}_t) = \frac{1}{1 + e^{-(\hat{y}_i \cdot \text{OMNI}_t)}}")
        
        # Execution Modifier Function
        st.markdown("**Execution Modifier Function (EMF):**")
        st.latex(r"\psi_i = \rho_i \cdot \frac{1}{\text{Spread}_i + \varepsilon} \cdot \left(1 - \frac{\text{Volatility}_i}{\text{VIX}_t + \varepsilon}\right) \cdot \text{Liquidity}_i")
        
        # Position Size Function
        st.markdown("**Position Size Function (PSF):**")
        st.latex(r"\text{Position}_i = \psi_i \cdot \min(\text{CapitalAvailable}_t, \text{RiskBudget}_i)")
        
        # Dynamic Threshold
        st.markdown("**Dynamic Threshold:**")
        st.latex(r"\tau_{\text{dynamic}} = \lambda_\tau \cdot \frac{\text{Spread}_i + \text{Volatility}_i}{\text{Liquidity}_i + \varepsilon}")
    
    with col2:
        st.markdown("### Execution Controls")
        
        # Trading symbol
        symbol = st.text_input("Trading Symbol", value="AAPL")
        
        # Alpha prediction input
        alpha_prediction = st.slider("Alpha Prediction", -2.0, 2.0, 0.6, 0.1)
        
        # OMNI score (get current or manual)
        use_current_omni = st.checkbox("Use Current OMNI Score", value=True)
        if use_current_omni:
            current_data = st.session_state.data_generator.generate_current_data()
            omni_score = st.session_state.omni_engine.calculate_omni_score(current_data)
            st.metric("Current OMNI Score", f"{omni_score:.3f}")
        else:
            omni_score = st.slider("Manual OMNI Score", 0.0, 1.0, 0.8, 0.05)
        
        # Entry price
        entry_price = st.number_input("Entry Price", value=150.00, step=0.01, format="%.2f")
    
    # Market conditions configuration
    st.markdown("### Market Conditions")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        spread = st.number_input("Bid-Ask Spread", value=0.001, step=0.0001, format="%.4f")
        volatility = st.number_input("Volatility", value=0.02, step=0.001, format="%.3f")
    
    with col2:
        liquidity = st.slider("Liquidity Percentile", 0.0, 1.0, 0.7, 0.05)
        vix = st.number_input("VIX Level", value=20.0, step=0.5, format="%.1f")
    
    with col3:
        volume = st.number_input("Volume", value=1000000, step=10000)
        depth = st.number_input("Order Book Depth", value=50000, step=1000)
    
    with col4:
        venue_alpha = st.slider("Venue Alpha Factor", 0.5, 2.0, 1.0, 0.1)
    
    # Risk parameters
    st.markdown("### Risk Parameters")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        max_position_size = st.number_input("Max Position Size", value=10000, step=100)
        capital_available = st.number_input("Capital Available", value=100000, step=1000)
    
    with col2:
        risk_budget = st.number_input("Risk Budget", value=5000, step=100)
        atr = st.number_input("ATR", value=0.015, step=0.001, format="%.3f")
    
    with col3:
        lambda_sl = st.slider("Stop Loss Multiplier (λ_SL)", 1.0, 5.0, 2.0, 0.1)
        lambda_tp = st.slider("Take Profit Multiplier (λ_TP)", 1.0, 10.0, 3.0, 0.1)
    
    with col4:
        lambda_tau = st.slider("Threshold Scaling (λ_τ)", 0.5, 3.0, 1.0, 0.1)
    
    # Create market conditions and risk parameters objects
    market_conditions = MarketConditions(
        spread=spread,
        volatility=volatility,
        liquidity=liquidity,
        vix=vix,
        volume=volume,
        depth=depth
    )
    
    risk_params = RiskParameters(
        max_position_size=max_position_size,
        capital_available=capital_available,
        risk_budget=risk_budget,
        atr=atr,
        lambda_sl=lambda_sl,
        lambda_tp=lambda_tp
    )
    
    # Update execution engine thresholds
    st.session_state.execution_engine.thresholds.lambda_tau = lambda_tau
    
    # Execute trade generation
    if st.button("🚀 Generate Trade Command", type="primary"):
        with st.spinner("Generating trade command with execution optimization..."):
            
            trade_command = st.session_state.execution_engine.generate_trade_command(
                symbol=symbol,
                alpha_prediction=alpha_prediction,
                omni_score=omni_score,
                market_conditions=market_conditions,
                risk_params=risk_params,
                entry_price=entry_price,
                venue_alpha=venue_alpha
            )
            
            if trade_command:
                st.success("Trade command generated successfully!")
                
                # Display trade command
                st.markdown("### Generated Trade Command")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Symbol", trade_command.symbol)
                    st.metric("Side", trade_command.side.name)
                
                with col2:
                    st.metric("Position Size", f"{trade_command.position_size:.2f}")
                    st.metric("Order Type", trade_command.order_type.value.upper())
                
                with col3:
                    if trade_command.price_level:
                        st.metric("Price Level", f"${trade_command.price_level:.2f}")
                    else:
                        st.metric("Price Level", "Market")
                    st.metric("Confidence", f"{trade_command.confidence:.3f}")
                
                with col4:
                    if trade_command.stop_loss:
                        st.metric("Stop Loss", f"${trade_command.stop_loss:.2f}")
                    if trade_command.take_profit:
                        st.metric("Take Profit", f"${trade_command.take_profit:.2f}")
                
                # Route score and execution details
                st.markdown("### Execution Details")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Route Score", f"{trade_command.route_score:.3f}")
                    st.metric("Timestamp", trade_command.timestamp.strftime("%H:%M:%S"))
                
                with col2:
                    # Calculate and display intermediate values
                    tis = st.session_state.execution_engine.calculate_trade_intensity_signal(alpha_prediction, omni_score)
                    emf = st.session_state.execution_engine.calculate_execution_modifier(tis, market_conditions)
                    tau_dynamic = st.session_state.execution_engine.calculate_dynamic_threshold(market_conditions)
                    
                    st.metric("Trade Intensity Signal (ρ)", f"{tis:.3f}")
                    st.metric("Execution Modifier (ψ)", f"{emf:.3f}")
                    st.metric("Dynamic Threshold (τ)", f"{tau_dynamic:.3f}")
                
                # Trade command JSON
                with st.expander("📋 Trade Command JSON"):
                    st.json(trade_command.to_dict())
            
            else:
                st.warning("No trade command generated. Check parameters and market conditions.")
    
    # Execution statistics and history
    st.markdown("### Execution Statistics")
    
    stats = st.session_state.execution_engine.get_execution_statistics()
    
    if stats['total_trades'] > 0:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Trades", stats['total_trades'])
            st.metric("Buy Trades", stats['buy_trades'])
        
        with col2:
            st.metric("Sell Trades", stats['sell_trades'])
            st.metric("Avg Position Size", f"{stats['avg_position_size']:.2f}")
        
        with col3:
            st.metric("Avg Confidence", f"{stats['avg_confidence']:.3f}")
            st.metric("Market Orders", stats['market_orders'])
        
        with col4:
            st.metric("Limit Orders", stats['limit_orders'])
            st.metric("VWAP Orders", stats['vwap_orders'])
        
        # Execution history chart
        if len(st.session_state.execution_engine.execution_history) > 1:
            history_df = pd.DataFrame([cmd.to_dict() for cmd in st.session_state.execution_engine.execution_history])
            history_df['timestamp'] = pd.to_datetime(history_df['timestamp'])
            
            # Position size over time
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=history_df['timestamp'],
                y=history_df['position_size'],
                mode='lines+markers',
                name='Position Size',
                line=dict(color='#1f77b4', width=2)
            ))
            fig.update_layout(
                title="Position Size History",
                xaxis_title="Time",
                yaxis_title="Position Size",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("No trades executed yet. Generate a trade command to see statistics.")
    
    # Reset execution history
    if st.button("🔄 Reset Execution History"):
        st.session_state.execution_engine.reset_history()
        st.success("Execution history reset!")
    
    # Execution framework explanation
    with st.expander("📚 Execution Framework Details"):
        st.markdown("""
        ### Complete Execution-Aware Framework
        
        **Trade Intensity Signal (TIS):**
        - Converts alpha predictions into normalized trade intensity using sigmoid activation
        - Incorporates OMNI confidence weighting
        - Output range: (0, 1) representing fraction of maximum allowed position
        
        **Execution Modifier Function (EMF):**
        - Adjusts trade intensity based on market microstructure
        - Considers bid-ask spread, volatility, and liquidity
        - Penalizes execution in poor market conditions
        
        **Position Size Function (PSF):**
        - Determines actual position size based on capital constraints
        - Incorporates risk budget and maximum position limits
        - Ensures proper risk management
        
        **Dynamic Threshold Calculation:**
        - Adapts decision thresholds based on market conditions
        - Higher thresholds in volatile or illiquid markets
        - Prevents over-trading in poor conditions
        
        **Order Type Selection:**
        - Market orders for urgent, high-confidence signals in liquid markets
        - Limit orders for moderate signals
        - VWAP/Dark pool for large orders or poor liquidity conditions
        
        **Risk Management:**
        - Automatic stop loss and take profit calculation using ATR
        - Position sizing based on volatility and risk budget
        - Execution venue optimization via route scoring
        """)

if __name__ == "__main__":
    main()
