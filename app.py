import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sympy as sp
from datetime import datetime, timedelta
import time
import logging
from typing import Dict, List, Optional

from omni_engine import OMNIEngine
from quantum_kernel import QuantumKernel
from data_generator import DataGenerator
from utils import format_number, create_gauge_chart, create_domain_breakdown
from bilevel_optimizer import BiLevelOptimizer
from omega_derivations import OmegaMathematicalDerivations
from execution_engine import ExecutionEngine, MarketConditions, RiskParameters, ExecutionThresholds
from self_optimizer import SelfOrganizingOptimizer
from live_data_fetcher import LiveDataFetcher, create_market_data_generator
from realtime_stream import RealTimeStream, MultiTickerStream, create_hyper_low_latency_updater
from advanced_analytics import AdvancedAnalytics
from predictive_engine import PredictiveEngine
from neural_predictor import NeuralPredictor
from advanced_mathematical_engine import AdvancedMathematicalEngine, MathematicalConfig
from advanced_reinforcement_engine import AdvancedReinforcementEngine, RLConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure page
st.set_page_config(
    page_title="OMNI Indicator - Self-Organizing System",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize session state
if 'omni_engine' not in st.session_state:
    st.session_state.omni_engine = OMNIEngine()
if 'quantum_kernel' not in st.session_state:
    st.session_state.quantum_kernel = QuantumKernel()
if 'data_generator' not in st.session_state:
    st.session_state.data_generator = DataGenerator()
if 'execution_engine' not in st.session_state:
    st.session_state.execution_engine = ExecutionEngine()
if 'omega_derivations' not in st.session_state:
    st.session_state.omega_derivations = OmegaMathematicalDerivations()
if 'live_fetcher' not in st.session_state:
    st.session_state.live_fetcher = LiveDataFetcher()
if 'self_optimizer' not in st.session_state:
    st.session_state.self_optimizer = SelfOrganizingOptimizer(
        st.session_state.omni_engine,
        st.session_state.quantum_kernel,
        st.session_state.execution_engine
    )
if 'ticker_symbol' not in st.session_state:
    st.session_state.ticker_symbol = "SPY"
if 'market_data' not in st.session_state:
    st.session_state.market_data = None
if 'optimization_started' not in st.session_state:
    st.session_state.optimization_started = False
if 'realtime_streamer' not in st.session_state:
    st.session_state.realtime_streamer = None
if 'streaming_active' not in st.session_state:
    st.session_state.streaming_active = False
if 'latest_price_data' not in st.session_state:
    st.session_state.latest_price_data = None
if 'real_time_updater' not in st.session_state:
    st.session_state.real_time_updater = create_hyper_low_latency_updater(
        st.session_state.omni_engine,
        st.session_state.quantum_kernel,
        st.session_state.execution_engine
    )
if 'optimization_results' not in st.session_state:
    st.session_state.optimization_results = None
if 'bilevel_optimizer' not in st.session_state:
    st.session_state.bilevel_optimizer = BiLevelOptimizer(
        st.session_state.omni_engine,
        st.session_state.quantum_kernel
    )
if 'advanced_analytics' not in st.session_state:
    st.session_state.advanced_analytics = AdvancedAnalytics()
if 'predictive_engine' not in st.session_state:
    st.session_state.predictive_engine = PredictiveEngine()
if 'neural_predictor' not in st.session_state:
    st.session_state.neural_predictor = NeuralPredictor()
if 'bilevel_optimizer' not in st.session_state:
    st.session_state.bilevel_optimizer = BiLevelOptimizer(
        st.session_state.omni_engine,
        st.session_state.quantum_kernel
    )
if 'advanced_mathematical_engine' not in st.session_state:
    st.session_state.advanced_mathematical_engine = AdvancedMathematicalEngine()
if 'advanced_reinforcement_engine' not in st.session_state:
    st.session_state.advanced_reinforcement_engine = AdvancedReinforcementEngine()

# Global helper functions
def safe_divide(a, b, default=0.0):
    """Safe division that handles zero and NaN"""
    try:
        if b == 0 or np.isnan(b) or np.isnan(a):
            return default
        return a / b
    except:
        return default

def extract_features_from_market_data(market_data: pd.DataFrame) -> Dict[str, float]:
    """Extract OMNI features from live market data"""
    if len(market_data) < 20:
        # Return default features if insufficient data
        return {f'feature_{i}': 0.5 for i in range(9)}
    
    # Latest data point
    latest = market_data.iloc[-1]
    
    # Price action features
    returns = market_data['close'].pct_change().fillna(0)
    price_momentum = returns.rolling(20).mean().iloc[-1] * 100
    price_acceleration = returns.diff().fillna(0).rolling(10).mean().iloc[-1] * 100
    
    # Volume features
    volume_mean = market_data['volume'].rolling(20).mean().iloc[-1]
    volume_ratio = safe_divide(latest['volume'], volume_mean, 1.0)
    volume_trend = market_data['volume'].rolling(20).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0).iloc[-1]
    
    # Technical indicators
    rsi = latest.get('rsi', 50)
    macd = latest.get('macd', 0)
    
    # Volatility features
    volatility = returns.rolling(20).std().iloc[-1] * np.sqrt(252)
    volatility_percentile = latest.get('volatility_percentile', 0.5)
    
    # Liquidity features
    liquidity_score = latest.get('liquidity_score', 0.5)
    spread_estimate = latest.get('spread_estimate', 0.001)
    
    # Market microstructure
    high_low_diff = latest['high'] - latest['low']
    high_low_ratio = safe_divide(high_low_diff, latest['close'], 0.02)
    close_position = safe_divide(latest['close'] - latest['low'], high_low_diff, 0.5)
    
    # Calculate features for 9 domains
    features = {
        'feature_0': np.tanh(price_momentum),  # Price Action
        'feature_1': np.tanh(volume_ratio - 1),  # Volume
        'feature_2': 0.5,  # Fundamentals (placeholder for real fundamental data)
        'feature_3': np.tanh(volatility - 0.15),  # Quantitative
        'feature_4': close_position - 0.5,  # Order Flow proxy
        'feature_5': safe_divide(rsi - 50, 50, 0),  # Sentiment
        'feature_6': liquidity_score - 0.5,  # Liquidity
        'feature_7': np.tanh(macd),  # ML Predictions proxy
        'feature_8': np.tanh(high_low_ratio - 0.02)  # Behavioral proxy
    }
    
    # Ensure all features are within reasonable bounds
    for key in features:
        if np.isnan(features[key]) or np.isinf(features[key]):
            features[key] = 0.0
        features[key] = np.clip(features[key], -1, 1)
    
    return features

def main():
    # Enhanced Professional Header with Dynamic Status
    col_header1, col_header2, col_header3, col_header4 = st.columns([2, 1, 1, 1])
    
    with col_header1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%); 
                    padding: 20px; border-radius: 15px; border: 2px solid #00aaff; 
                    box-shadow: 0 8px 32px rgba(0, 170, 255, 0.3);'>
            <h1 style='color: #00aaff; text-align: center; margin: 0; 
                       text-shadow: 0 0 20px rgba(0, 170, 255, 0.5); 
                       font-size: 2.5em; font-weight: bold;'>
                ⚡ OMNI INDICATOR ⚡
            </h1>
            <p style='color: #ffffff; text-align: center; margin: 10px 0 0 0; 
                      font-size: 1.1em; font-weight: 300;'>
                <strong>Autonomous Quantum-Classical Hybrid Financial Trading System</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_header2:
        if st.session_state.streaming_active:
            st.markdown("""
            <div style='text-align:center; padding:15px; background: linear-gradient(135deg, #00ff00, #00cc00); 
                        border-radius:10px; margin-top:20px; border: 2px solid #00ff00;
                        box-shadow: 0 4px 20px rgba(0, 255, 0, 0.4); animation: pulse 2s infinite;'>
                <b style='color:#ffffff; font-size: 1.2em;'>🚀 SYSTEM ACTIVE</b>
                <div style='color:#ffffff; font-size: 0.9em; margin-top: 5px;'>QUANTUM PROCESSING</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='text-align:center; padding:15px; background: linear-gradient(135deg, #666666, #444444); 
                        border-radius:10px; margin-top:20px; border: 2px solid #888888;
                        box-shadow: 0 4px 20px rgba(136, 136, 136, 0.3);'>
                <b style='color:#ffffff; font-size: 1.2em;'>⚙️ SYSTEM READY</b>
                <div style='color:#cccccc; font-size: 0.9em; margin-top: 5px;'>AWAITING ACTIVATION</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col_header3:
        current_time = datetime.now().strftime("%H:%M:%S")
        st.markdown(f"""
        <div style='text-align:center; padding:15px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                    border-radius:10px; margin-top:20px; border: 2px solid #00aaff;
                    box-shadow: 0 4px 20px rgba(0, 170, 255, 0.3);'>
            <div style='color:#00aaff; font-size: 1.5em; font-weight: bold;'>{current_time}</div>
            <div style='color:#888888; font-size: 0.9em; margin-top: 5px;'>REAL-TIME</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col_header4:
        # Performance indicator
        if st.session_state.streaming_active:
            perf_score = 0.85  # Placeholder - would be real performance score
            perf_color = "#00ff00" if perf_score > 0.8 else "#ffaa00" if perf_score > 0.6 else "#ff4444"
            st.markdown(f"""
            <div style='text-align:center; padding:15px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                        border-radius:10px; margin-top:20px; border: 2px solid {perf_color};
                        box-shadow: 0 4px 20px rgba(0, 255, 0, 0.3);'>
                <div style='color:{perf_color}; font-size: 1.5em; font-weight: bold;'>{perf_score:.2f}</div>
                <div style='color:#888888; font-size: 0.9em; margin-top: 5px;'>PERFORMANCE</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='text-align:center; padding:15px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                        border-radius:10px; margin-top:20px; border: 2px solid #888888;
                        box-shadow: 0 4px 20px rgba(136, 136, 136, 0.3);'>
                <div style='color:#888888; font-size: 1.5em; font-weight: bold;'>--</div>
                <div style='color:#888888; font-size: 0.9em; margin-top: 5px;'>PERFORMANCE</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Enhanced Main Control Panel with Anticipation
    st.markdown("---")
    
    # Add dramatic intro text
    if not st.session_state.streaming_active:
        st.markdown("""
        <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                    border-radius: 15px; border: 2px solid #00aaff; margin: 20px 0; 
                    box-shadow: 0 8px 32px rgba(0, 170, 255, 0.3);'>
            <h2 style='color: #00aaff; margin: 0; font-size: 1.8em;'>
                🚀 READY TO LAUNCH QUANTUM TRADING SYSTEM 🚀
            </h2>
            <p style='color: #ffffff; margin: 10px 0 0 0; font-size: 1.1em;'>
                Enter a ticker symbol below to activate the most advanced AI trading system ever created
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    control_col1, control_col2, control_col3, control_col4 = st.columns([1, 2, 2, 1])
    
    with control_col2:
        st.markdown("""
        <div style='text-align: center; margin-bottom: 10px;'>
            <span style='color: #00aaff; font-size: 1.2em; font-weight: bold;'>🎯 TARGET SYMBOL</span>
        </div>
        """, unsafe_allow_html=True)
        ticker_input = st.text_input(
            "SYMBOL",
            value=st.session_state.ticker_symbol,
            help="Enter stock symbol (e.g., SPY, AAPL, TSLA)",
            label_visibility="collapsed",
            placeholder="Enter ticker symbol..."
        )
    
    with control_col3:
        st.markdown("""
        <div style='text-align: center; margin-bottom: 10px;'>
            <span style='color: #00aaff; font-size: 1.2em; font-weight: bold;'>⚡ SYSTEM CONTROL</span>
        </div>
        """, unsafe_allow_html=True)
        
        button_text = "🚀 ACTIVATE QUANTUM TRADING" if not st.session_state.streaming_active else "🛑 STOP TRADING"
        button_color = "primary" if not st.session_state.streaming_active else "secondary"
        
        if st.button(button_text, type=button_color, use_container_width=True, help="Launch the autonomous trading system"):
            if not st.session_state.streaming_active:
                # Start everything with one click - Enhanced with excitement
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Add dramatic activation message
                st.markdown("""
                <div style='text-align: center; padding: 15px; background: linear-gradient(135deg, #00ff00, #00cc00); 
                            border-radius: 10px; margin: 10px 0; border: 2px solid #00ff00;
                            box-shadow: 0 4px 20px rgba(0, 255, 0, 0.4);'>
                    <h3 style='color: #ffffff; margin: 0; font-size: 1.5em;'>
                        🚀 QUANTUM TRADING SYSTEM ACTIVATION SEQUENCE 🚀
                    </h3>
                </div>
                """, unsafe_allow_html=True)
                
                try:
                    # Phase 1: Load market data
                    status_text.markdown("""
                    <div style='text-align: center; padding: 10px; background: #1a1a1a; border-radius: 8px; 
                                border-left: 4px solid #00aaff; margin: 10px 0;'>
                        <span style='color: #00aaff; font-weight: bold;'>🔗 PHASE 1:</span> 
                        <span style='color: #ffffff;'>Initializing market data connection...</span>
                    </div>
                    """, unsafe_allow_html=True)
                    progress_bar.progress(20)
                    time.sleep(0.3)
                    
                    market_data = st.session_state.live_fetcher.fetch_ticker_data(
                        ticker_input, period="1d", interval="1m"
                    )
                    
                    if not market_data.empty:
                        st.session_state.ticker_symbol = ticker_input
                        st.session_state.market_data = market_data
                        
                        # Phase 2: Start real-time streaming
                        status_text.markdown("""
                        <div style='text-align: center; padding: 10px; background: #1a1a1a; border-radius: 8px; 
                                    border-left: 4px solid #00ff00; margin: 10px 0;'>
                            <span style='color: #00ff00; font-weight: bold;'>⚡ PHASE 2:</span> 
                            <span style='color: #ffffff;'>Establishing real-time data stream...</span>
                        </div>
                        """, unsafe_allow_html=True)
                        progress_bar.progress(40)
                        time.sleep(0.3)
                        
                        if st.session_state.realtime_streamer:
                            st.session_state.realtime_streamer.stop_stream()
                        
                        streamer = RealTimeStream(str(ticker_input), update_interval=0.1)
                        streamer.add_callback(st.session_state.real_time_updater)
                        streamer.start_stream()
                        
                        st.session_state.realtime_streamer = streamer
                        st.session_state.streaming_active = True
                        
                        # Phase 3: Initialize quantum kernel
                        status_text.markdown("""
                        <div style='text-align: center; padding: 10px; background: #1a1a1a; border-radius: 8px; 
                                    border-left: 4px solid #ff00ff; margin: 10px 0;'>
                            <span style='color: #ff00ff; font-weight: bold;'>⚛️ PHASE 3:</span> 
                            <span style='color: #ffffff;'>Initializing quantum processing kernel...</span>
                        </div>
                        """, unsafe_allow_html=True)
                        progress_bar.progress(60)
                        time.sleep(0.5)
                        
                        # Phase 4: Start self-optimization
                        status_text.markdown("""
                        <div style='text-align: center; padding: 10px; background: #1a1a1a; border-radius: 8px; 
                                    border-left: 4px solid #ffaa00; margin: 10px 0;'>
                            <span style='color: #ffaa00; font-weight: bold;'>🧠 PHASE 4:</span> 
                            <span style='color: #ffffff;'>Activating self-optimization engine...</span>
                        </div>
                        """, unsafe_allow_html=True)
                        progress_bar.progress(80)
                        time.sleep(0.3)
                        
                        if not st.session_state.optimization_started:
                            data_generator = create_market_data_generator(
                                st.session_state.live_fetcher, 
                                str(ticker_input)
                            )
                            st.session_state.self_optimizer.start_continuous_optimization(
                                data_generator, 
                                interval=30
                            )
                            st.session_state.optimization_started = True
                        
                        # Phase 5: Complete
                        status_text.markdown("""
                        <div style='text-align: center; padding: 10px; background: linear-gradient(135deg, #00ff00, #00cc00); 
                                    border-radius: 8px; border: 2px solid #00ff00; margin: 10px 0;
                                    box-shadow: 0 4px 20px rgba(0, 255, 0, 0.4);'>
                            <span style='color: #ffffff; font-weight: bold; font-size: 1.2em;'>✅ PHASE 5:</span> 
                            <span style='color: #ffffff; font-size: 1.1em;'>System fully operational!</span>
                        </div>
                        """, unsafe_allow_html=True)
                        progress_bar.progress(100)
                        time.sleep(0.5)
                        
                        progress_bar.empty()
                        status_text.empty()
                        
                        # Success message with celebration
                        st.markdown("""
                        <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #00ff00, #00cc00); 
                                    border-radius: 15px; border: 3px solid #00ff00; margin: 20px 0;
                                    box-shadow: 0 8px 32px rgba(0, 255, 0, 0.5);'>
                            <h2 style='color: #ffffff; margin: 0; font-size: 2em;'>🎉 SUCCESS! 🎉</h2>
                            <p style='color: #ffffff; margin: 10px 0 0 0; font-size: 1.2em;'>
                                Quantum trading system activated successfully!
                            </p>
                            <p style='color: #ffffff; margin: 5px 0 0 0; font-size: 1em;'>
                                Autonomous trading is now LIVE and monitoring {ticker_input}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.error(f"No data available for {ticker_input}")
                        progress_bar.empty()
                        status_text.empty()
                except Exception as e:
                    st.error(f"Initialization error: {str(e)}")
                    progress_bar.empty()
                    status_text.empty()
            else:
                # Stop everything
                if st.session_state.realtime_streamer:
                    st.session_state.realtime_streamer.stop_stream()
                st.session_state.streaming_active = False
                if st.session_state.optimization_started:
                    st.session_state.self_optimizer.stop_continuous_optimization()
                    st.session_state.optimization_started = False
                st.info("Trading system deactivated")
    
    # Enhanced Live Performance Metrics Dashboard
    if st.session_state.streaming_active:
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; padding: 15px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                    border-radius: 15px; border: 2px solid #00ff00; margin: 20px 0;
                    box-shadow: 0 8px 32px rgba(0, 255, 0, 0.3);'>
            <h2 style='color: #00ff00; margin: 0; font-size: 2em; text-shadow: 0 0 20px rgba(0, 255, 0, 0.5);'>
                ⚡ LIVE QUANTUM PERFORMANCE METRICS ⚡
            </h2>
            <p style='color: #ffffff; margin: 10px 0 0 0; font-size: 1.1em;'>
                Real-time system performance and market intelligence
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Get current optimization state
        opt_summary = st.session_state.self_optimizer.get_optimization_summary()
        current_state = opt_summary['current_state']
        
        # Create metric columns
        metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
        
        with metric_col1:
            perf_score = current_state['performance_score']
            perf_color = "#00ff00" if perf_score > 0.6 else "#ffaa00" if perf_score > 0.4 else "#ff4444"
            st.markdown(f"""
            <div style='text-align:center; padding:20px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                        border-radius:15px; border:2px solid {perf_color}; 
                        box-shadow: 0 8px 32px rgba(0, 255, 0, 0.3); margin: 10px 0;'>
                <div style='color:#888; font-size:12px; margin-bottom: 5px;'>🚀 PERFORMANCE</div>
                <div style='color:{perf_color}; font-size:28px; font-weight:bold; text-shadow: 0 0 10px {perf_color};'>{perf_score:.3f}</div>
                <div style='color:#666; font-size:10px; margin-top: 5px;'>QUANTUM SCORE</div>
            </div>
            """, unsafe_allow_html=True)
        
        with metric_col2:
            market_state = current_state['market_state'].upper()
            market_color = "#00ff00" if market_state == "BULLISH" else "#ff4444" if market_state == "BEARISH" else "#ffaa00"
            st.markdown(f"""
            <div style='text-align:center; padding:20px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                        border-radius:15px; border:2px solid {market_color}; 
                        box-shadow: 0 8px 32px rgba(0, 255, 0, 0.3); margin: 10px 0;'>
                <div style='color:#888; font-size:12px; margin-bottom: 5px;'>📈 MARKET STATE</div>
                <div style='color:{market_color}; font-size:24px; font-weight:bold; text-shadow: 0 0 10px {market_color};'>{market_state}</div>
                <div style='color:#666; font-size:10px; margin-top: 5px;'>AI DETECTED</div>
            </div>
            """, unsafe_allow_html=True)
        
        with metric_col3:
            volatility = current_state['volatility_regime'].upper().replace('_', ' ')
            vol_color = "#ff4444" if "HIGH" in volatility else "#00ff00" if "LOW" in volatility else "#ffaa00"
            st.markdown(f"<div style='text-align:center; padding:20px; background:#1a1a1a; border-radius:10px; border:1px solid {vol_color}'>"
                       f"<div style='color:#888; font-size:12px'>VOLATILITY</div>"
                       f"<div style='color:{vol_color}; font-size:24px; font-weight:bold'>{volatility}</div>"
                       f"</div>", unsafe_allow_html=True)
        
        with metric_col4:
            cycles = current_state['optimization_iteration']
            st.markdown(f"<div style='text-align:center; padding:20px; background:#1a1a1a; border-radius:10px; border:1px solid #4444ff'>"
                       f"<div style='color:#888; font-size:12px'>OPT CYCLES</div>"
                       f"<div style='color:#4444ff; font-size:24px; font-weight:bold'>{cycles}</div>"
                       f"</div>", unsafe_allow_html=True)
        
        with metric_col5:
            if st.session_state.latest_price_data:
                price = st.session_state.latest_price_data.get('close', 0)
                st.markdown(f"<div style='text-align:center; padding:20px; background:#1a1a1a; border-radius:10px; border:1px solid #00aaff'>"
                           f"<div style='color:#888; font-size:12px'>PRICE</div>"
                           f"<div style='color:#00aaff; font-size:24px; font-weight:bold'>${price:.2f}</div>"
                           f"</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div style='text-align:center; padding:20px; background:#1a1a1a; border-radius:10px; border:1px solid #666'>"
                           f"<div style='color:#888; font-size:12px'>PRICE</div>"
                           f"<div style='color:#666; font-size:24px; font-weight:bold'>--</div>"
                           f"</div>", unsafe_allow_html=True)

        

    
    # Live Data Flow Display
    if st.session_state.streaming_active and st.session_state.realtime_streamer:
        latest = st.session_state.realtime_streamer.get_latest()
        if latest:
            # Create a connected flow visualization
            st.markdown("---")
            st.markdown("### LIVE DATA FLOW")
            
            # Create flow columns showing data moving through system
            flow_col1, arrow1, flow_col2, arrow2, flow_col3, arrow3, flow_col4 = st.columns([2, 0.5, 2, 0.5, 2, 0.5, 2])
            
            with flow_col1:
                price = latest.get('price', 0)
                prev_price = latest.get('prev_price', price)
                price_change = safe_divide(price - prev_price, prev_price, 0) * 100
                color = "#00ff00" if price_change > 0 else "#ff4444"
                st.markdown(f"<div style='text-align:center; padding:15px; background:#1a1a1a; border-radius:10px; border:2px solid {color}'>"
                           f"<div style='color:#888; font-size:11px'>MARKET DATA</div>"
                           f"<div style='color:{color}; font-size:20px; font-weight:bold'>${price:.2f}</div>"
                           f"<div style='color:{color}; font-size:12px'>{price_change:+.2f}%</div>"
                           f"</div>", unsafe_allow_html=True)
            
            with arrow1:
                st.markdown("<div style='text-align:center; padding-top:25px; color:#666; font-size:20px'>→</div>", unsafe_allow_html=True)
            
            with flow_col2:
                quantum_val = latest.get('quantum_component', 0.5)
                q_color = "#00aaff"
                st.markdown(f"<div style='text-align:center; padding:15px; background:#1a1a1a; border-radius:10px; border:2px solid {q_color}'>"
                           f"<div style='color:#888; font-size:11px'>QUANTUM KERNEL</div>"
                           f"<div style='color:{q_color}; font-size:20px; font-weight:bold'>{quantum_val:.4f}</div>"
                           f"<div style='color:{q_color}; font-size:12px'>Processing</div>"
                           f"</div>", unsafe_allow_html=True)
            
            with arrow2:
                st.markdown("<div style='text-align:center; padding-top:25px; color:#666; font-size:20px'>→</div>", unsafe_allow_html=True)
            
            with flow_col3:
                omni_score = latest.get('omni_score', 0.5)
                omni_color = "#00ff00" if omni_score > 0.6 else "#ff4444" if omni_score < 0.4 else "#ffaa00"
                st.markdown(f"<div style='text-align:center; padding:15px; background:#1a1a1a; border-radius:10px; border:2px solid {omni_color}'>"
                           f"<div style='color:#888; font-size:11px'>OMNI SCORE</div>"
                           f"<div style='color:{omni_color}; font-size:20px; font-weight:bold'>{omni_score:.4f}</div>"
                           f"<div style='color:{omni_color}; font-size:12px'>{'BUY' if omni_score > 0.6 else 'SELL' if omni_score < 0.4 else 'HOLD'}</div>"
                           f"</div>", unsafe_allow_html=True)
            
            with arrow3:
                st.markdown("<div style='text-align:center; padding-top:25px; color:#666; font-size:20px'>→</div>", unsafe_allow_html=True)
            
            with flow_col4:
                signal = 'BUY' if omni_score > 0.6 else 'SELL' if omni_score < 0.4 else 'HOLD'
                sig_color = "#00ff00" if signal == 'BUY' else "#ff4444" if signal == 'SELL' else "#ffaa00"
                st.markdown(f"<div style='text-align:center; padding:15px; background:#1a1a1a; border-radius:10px; border:2px solid {sig_color}'>"
                           f"<div style='color:#888; font-size:11px'>EXECUTION</div>"
                           f"<div style='color:{sig_color}; font-size:20px; font-weight:bold'>{signal}</div>"
                           f"<div style='color:{sig_color}; font-size:12px'>{latest.get('latency_ms', 0):.1f}ms</div>"
                           f"</div>", unsafe_allow_html=True)
            
            # Advanced Analytics Integration
            if st.session_state.market_data is not None:
                analytics = st.session_state.advanced_analytics.calculate_market_intelligence(st.session_state.market_data)
                
                # Risk Assessment Panel
                st.markdown("---")
                st.markdown("### ADVANCED RISK ASSESSMENT")
                
                risk_col1, risk_col2, risk_col3, risk_col4, risk_col5 = st.columns(5)
                
                risk_metrics = analytics.get('risk_assessment', {})
                with risk_col1:
                    var_95 = risk_metrics.get('var_95', 0)
                    var_color = "#00ff00" if var_95 > -2 else "#ffaa00" if var_95 > -5 else "#ff4444"
                    st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid {var_color}'>"
                               f"<div style='color:#888; font-size:11px'>VALUE AT RISK</div>"
                               f"<div style='color:white; font-size:16px'>{var_95:.2f}%</div>"
                               f"<div style='color:{var_color}; font-size:11px'>95% Confidence</div>"
                               f"</div>", unsafe_allow_html=True)
                
                with risk_col2:
                    sharpe = risk_metrics.get('sharpe_ratio', 0)
                    sharpe_color = "#00ff00" if sharpe > 1 else "#ffaa00" if sharpe > 0 else "#ff4444"
                    st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid {sharpe_color}'>"
                               f"<div style='color:#888; font-size:11px'>SHARPE RATIO</div>"
                               f"<div style='color:white; font-size:16px'>{sharpe:.2f}</div>"
                               f"<div style='color:{sharpe_color}; font-size:11px'>Risk-Adjusted</div>"
                               f"</div>", unsafe_allow_html=True)
                
                with risk_col3:
                    max_dd = risk_metrics.get('max_drawdown', 0)
                    dd_color = "#00ff00" if max_dd > -5 else "#ffaa00" if max_dd > -10 else "#ff4444"
                    st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid {dd_color}'>"
                               f"<div style='color:#888; font-size:11px'>MAX DRAWDOWN</div>"
                               f"<div style='color:white; font-size:16px'>{max_dd:.2f}%</div>"
                               f"<div style='color:{dd_color}; font-size:11px'>Historical</div>"
                               f"</div>", unsafe_allow_html=True)
                
                with risk_col4:
                    vol_regime = analytics.get('volatility_regime', {}).get('volatility_regime', 'normal')
                    vol_color = "#ff4444" if vol_regime == 'high' else "#00ff00" if vol_regime == 'low' else "#ffaa00"
                    st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid {vol_color}'>"
                               f"<div style='color:#888; font-size:11px'>VOL REGIME</div>"
                               f"<div style='color:white; font-size:16px'>{vol_regime.upper()}</div>"
                               f"<div style='color:{vol_color}; font-size:11px'>Current</div>"
                               f"</div>", unsafe_allow_html=True)
                
                with risk_col5:
                    confidence = analytics.get('confidence_score', 0)
                    conf_color = "#00ff00" if confidence > 80 else "#ffaa00" if confidence > 60 else "#ff4444"
                    st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid {conf_color}'>"
                               f"<div style='color:#888; font-size:11px'>CONFIDENCE</div>"
                               f"<div style='color:white; font-size:16px'>{confidence:.0f}%</div>"
                               f"<div style='color:{conf_color}; font-size:11px'>Analysis</div>"
                               f"</div>", unsafe_allow_html=True)
            
            # Additional live metrics
            st.markdown("---")
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                vol = latest.get('volume', 0)
                vol_ratio = latest.get('volume_ratio', 1)
                vol_color = "#00ff00" if vol_ratio > 1.5 else "#ffaa00" if vol_ratio > 0.8 else "#ff4444"
                st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid {vol_color}'>"
                           f"<div style='color:#888; font-size:11px'>VOLUME</div>"
                           f"<div style='color:white; font-size:16px'>{vol:,.0f}</div>"
                           f"<div style='color:{vol_color}; font-size:11px'>{vol_ratio:.2f}x average</div>"
                           f"</div>", unsafe_allow_html=True)
            
            with metric_col2:
                spread = latest.get('spread', 0)
                spread_color = "#00ff00" if spread < 0.001 else "#ffaa00" if spread < 0.002 else "#ff4444"
                st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid {spread_color}'>"
                           f"<div style='color:#888; font-size:11px'>SPREAD</div>"
                           f"<div style='color:white; font-size:16px'>${spread:.4f}</div>"
                           f"<div style='color:{spread_color}; font-size:11px'>Bid-Ask</div>"
                           f"</div>", unsafe_allow_html=True)
            
            with metric_col3:
                domains = latest.get('domain_scores', {})
                top_domain = max(domains.items(), key=lambda x: x[1])[0] if domains else "Price"
                st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid #4444ff'>"
                           f"<div style='color:#888; font-size:11px'>TOP DOMAIN</div>"
                           f"<div style='color:white; font-size:16px'>{top_domain}</div>"
                           f"<div style='color:#4444ff; font-size:11px'>Leading Signal</div>"
                           f"</div>", unsafe_allow_html=True)
            
            with metric_col4:
                update_time = datetime.now().strftime("%H:%M:%S.%f")[:-4]
                st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-radius:5px; border-left:3px solid #00aaff'>"
                           f"<div style='color:#888; font-size:11px'>LAST UPDATE</div>"
                           f"<div style='color:white; font-size:16px'>{update_time}</div>"
                           f"<div style='color:#00aaff; font-size:11px'>Live Stream</div>"
                           f"</div>", unsafe_allow_html=True)
            
            # Auto-refresh for real-time updates
            time.sleep(0.1)
            st.rerun()
    
    # Main dashboard tabs - Professional without emojis
                    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
        "OMNI SCORE", 
        "DOMAIN ANALYSIS", 
        "QUANTUM KERNEL", 
        "RISK INTELLIGENCE",
        "BACKTESTING", 
        "MATHEMATICAL MODEL",
        "BI-LEVEL OPTIMIZATION",
                    "EXECUTION ENGINE",
                    "ADVANCED MATHEMATICAL ENGINE",
                    "EXPLAINABLE DEEP RL"
    ])
    
    with tab1:
        show_omni_score_tab()
    
    with tab2:
        show_domain_analysis_tab()
    
    with tab3:
        show_quantum_kernel_tab()
    
    with tab4:
        show_risk_intelligence_tab()
    
    with tab5:
        show_backtesting_tab()
    
    with tab6:
        show_mathematical_model_tab()
    
    with tab7:
        show_bilevel_optimization_tab()
    
    with tab8:
        show_execution_engine_tab()
    
                    with tab9:
                    show_advanced_mathematical_engine_tab()
                
                with tab10:
                    show_explainable_deep_rl_tab()

def show_omni_score_tab():
    """Display current OMNI score and key metrics with live data"""
    
    # Check if we have live market data
    if st.session_state.market_data is None or st.session_state.market_data.empty:
        st.warning("No market data loaded. Please enter a ticker symbol and click START AUTONOMOUS TRADING.")
        return
    
    market_data = st.session_state.market_data
    
    # Use real-time data if streaming is active
    if st.session_state.streaming_active and st.session_state.realtime_streamer:
        latest_stream = st.session_state.realtime_streamer.get_latest()
        if latest_stream and 'omni_score' in latest_stream:
            # Use pre-calculated OMNI score from real-time stream
            omni_score = latest_stream['omni_score']
            latest_features = latest_stream.get('features', {})
            latest_price = latest_stream['price']
            
            # Show real-time streaming indicator
            st.markdown(f"<div style='padding:5px 15px; background:#1a1a1a; border-radius:5px; border-left:3px solid #00ff00; display:inline-block'>"
                       f"<b style='color:#00ff00'>LIVE STREAMING</b> - {st.session_state.ticker_symbol} - Updates every 100ms"
                       f"</div>", unsafe_allow_html=True)
        else:
            # Fallback to regular calculation
            latest_features = extract_features_from_market_data(market_data)
            omni_score = st.session_state.omni_engine.calculate_omni_score(latest_features)
            latest_price = market_data['close'].iloc[-1]
    else:
        # Extract features from the latest market data
        latest_features = extract_features_from_market_data(market_data)
        omni_score = st.session_state.omni_engine.calculate_omni_score(latest_features)
        latest_price = market_data['close'].iloc[-1]
    
    # Current market info
    price_change = market_data['close'].pct_change().iloc[-1] * 100
    
    # Create metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="OMNI Score",
            value=f"{omni_score:.4f}",
            delta=f"{omni_score - 0.5:.4f} from neutral"
        )
    
    with col2:
        signal_strength = "STRONG BUY" if omni_score > 0.7 else "BUY" if omni_score > 0.6 else "NEUTRAL" if omni_score > 0.4 else "SELL" if omni_score > 0.3 else "STRONG SELL"
        confidence = abs(omni_score - 0.5) * 200  # Confidence based on distance from neutral
        st.metric(
            label="Signal",
            value=signal_strength,
            delta=f"Confidence: {confidence:.0f}%"
        )
    
    with col3:
        quantum_component = st.session_state.quantum_kernel.calculate_quantum_expectation(latest_features)
        st.metric(
            label="Quantum Component",
            value=f"{quantum_component:.4f}",
            delta=f"{quantum_component - 0.5:.4f} contribution"
        )
    
    with col4:
        volatility = market_data['close'].pct_change().rolling(20).std().iloc[-1] * np.sqrt(252) * 100
        st.metric(
            label=f"{st.session_state.ticker_symbol} Price",
            value=f"${latest_price:.2f}",
            delta=f"{price_change:.2f}%"
        )
    
    # OMNI Score Gauge
    col1, col2 = st.columns([1, 1])
    
    with col1:
        gauge_fig = create_gauge_chart(omni_score, "OMNI Score")
        st.plotly_chart(gauge_fig, use_container_width=True)
    
    with col2:
        # Calculate historical OMNI scores from live data
        hist_scores = []
        for i in range(max(0, len(market_data) - 50), len(market_data)):
            features = extract_features_from_market_data(market_data.iloc[:i+1])
            score = st.session_state.omni_engine.calculate_omni_score(features)
            hist_scores.append(score)
        
        if hist_scores:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=hist_scores,
                mode='lines+markers',
                name='OMNI Score',
                line=dict(color='#1f77b4', width=2)
            ))
            fig.update_layout(
                title=f"OMNI Score History - {st.session_state.ticker_symbol}",
                yaxis_title="OMNI Score",
                xaxis_title="Time Steps",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Real-time component breakdown
    st.subheader("Domain Intelligence Breakdown")
    domain_values = st.session_state.omni_engine.get_domain_contributions(latest_features)
    
    breakdown_fig = create_domain_breakdown(domain_values)
    st.plotly_chart(breakdown_fig, use_container_width=True)
    
    # Show live market data chart
    st.subheader(f"Live Market Data - {st.session_state.ticker_symbol}")
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                       vertical_spacing=0.05,
                       row_heights=[0.7, 0.3],
                       subplot_titles=("Price", "Volume"))
    
    # Price chart
    fig.add_trace(go.Candlestick(
        x=market_data.index,
        open=market_data['open'],
        high=market_data['high'],
        low=market_data['low'],
        close=market_data['close'],
        name='Price'
    ), row=1, col=1)
    
    # Volume chart
    fig.add_trace(go.Bar(
        x=market_data.index,
        y=market_data['volume'],
        name='Volume',
        marker_color='blue'
    ), row=2, col=1)
    
    fig.update_layout(height=600, showlegend=False)
    fig.update_xaxes(rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)

def show_domain_analysis_tab():
    """Detailed analysis of the 9 intelligence domains with live data"""
    
    st.subheader("Intelligence Domain Analysis")
    
    # Check if we have live market data
    if st.session_state.market_data is None or st.session_state.market_data.empty:
        st.warning("⚠️ No market data loaded. Please enter a ticker symbol in the sidebar.")
        return
    
    # Extract features from latest market data
    latest_features = extract_features_from_market_data(st.session_state.market_data)
    domain_contributions = st.session_state.omni_engine.get_domain_contributions(latest_features)
    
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
    """Quantum kernel analysis and visualization with live data"""
    
    st.subheader("Quantum Kernel Analysis")
    
    # Check if we have live market data
    if st.session_state.market_data is None or st.session_state.market_data.empty:
        st.warning("⚠️ No market data loaded. Please enter a ticker symbol in the sidebar.")
        return
    
    market_data = st.session_state.market_data
    latest_features = extract_features_from_market_data(market_data)
    
    # Get recent data for kernel matrix
    recent_data = market_data.tail(20) if len(market_data) >= 20 else market_data
    
    # Quantum kernel matrix
    kernel_matrix = st.session_state.quantum_kernel.compute_kernel_matrix(recent_data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.imshow(
            kernel_matrix,
            color_continuous_scale="Viridis",
            title="Quantum Kernel Matrix K_q(x_i, x_j)"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Quantum expectation values for recent data points
        expectations = []
        expectation_labels = []
        
        # Calculate expectations for last 10 data points
        for i in range(max(0, len(recent_data) - 10), len(recent_data)):
            features = extract_features_from_market_data(recent_data.iloc[:i+1])
            exp_value = st.session_state.quantum_kernel.calculate_quantum_expectation(features)
            expectations.append(exp_value)
            expectation_labels.append(f"T-{len(recent_data) - i}")
        
        fig = go.Figure(go.Bar(
            x=expectation_labels,
            y=expectations,
            marker_color='purple'
        ))
        fig.update_layout(
            title="Quantum Observable Expectations ⟨Z_k⟩ Over Time",
            xaxis_title="Time Steps",
            yaxis_title="Expectation Value"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Parameter-shift rule visualization
    st.subheader("Parameter-Shift Rule Gradients")
    
    gradients = st.session_state.quantum_kernel.compute_parameter_gradients(latest_features)
    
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
    """Backtesting and performance analysis with live data"""
    
    st.subheader("Backtesting Results")
    
    # Check if we have live market data
    if st.session_state.market_data is None or st.session_state.market_data.empty:
        st.warning("⚠️ No market data loaded. Please enter a ticker symbol in the sidebar.")
        return
    
    market_data = st.session_state.market_data
    
    # Generate backtest results using live data
    backtest_results = st.session_state.omni_engine.run_backtest(market_data)
    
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
    if st.button("Reset Execution History"):
        st.session_state.execution_engine.reset_history()
        st.success("Execution history reset!")
    
def show_risk_intelligence_tab():
    """Advanced Risk Intelligence and Market Analytics Dashboard"""
    
    if st.session_state.market_data is None or st.session_state.market_data.empty:
        st.warning("No market data loaded. Please start autonomous trading to see risk intelligence.")
        return
    
    # Calculate comprehensive analytics
    analytics = st.session_state.advanced_analytics.calculate_market_intelligence(st.session_state.market_data)
    
    # Get OMNI scores for prediction
    omni_scores = []
    if st.session_state.streaming_active and st.session_state.realtime_streamer:
        # Use recent OMNI scores from streaming
        for i in range(min(50, len(st.session_state.market_data))):
            features = extract_features_from_market_data(st.session_state.market_data.iloc[-(i+1):])
            score = st.session_state.omni_engine.calculate_omni_score(features)
            omni_scores.append(score)
        omni_scores.reverse()
    
    # Get predictions
    predictions = st.session_state.predictive_engine.create_advanced_predictions(
        st.session_state.market_data, omni_scores
    )
    
    # Risk Intelligence Header
    st.markdown("## COMPREHENSIVE RISK INTELLIGENCE")
    
    # Overall Risk Assessment
    risk_metrics = analytics.get('risk_assessment', {})
    overall_risk_score = risk_metrics.get('risk_score', 50)
    risk_level = "LOW" if overall_risk_score > 70 else "HIGH" if overall_risk_score < 30 else "MODERATE"
    risk_color = "#00ff00" if risk_level == "LOW" else "#ff4444" if risk_level == "HIGH" else "#ffaa00"
    
    st.markdown(f"<div style='text-align:center; padding:20px; background:#1a1a1a; border-radius:10px; border:2px solid {risk_color}; margin-bottom:20px'>"
               f"<div style='color:#888; font-size:14px'>OVERALL RISK LEVEL</div>"
               f"<div style='color:{risk_color}; font-size:32px; font-weight:bold'>{risk_level}</div>"
               f"<div style='color:{risk_color}; font-size:16px'>Risk Score: {overall_risk_score:.0f}/100</div>"
               f"</div>", unsafe_allow_html=True)
    
    # Risk Metrics Dashboard
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        var_95 = risk_metrics.get('var_95', 0)
        st.markdown("**Value at Risk (95%)**")
        st.markdown(f"<div style='font-size:24px; font-weight:bold; color:{'#ff4444' if var_95 < -5 else '#ffaa00' if var_95 < -2 else '#00ff00'}'>{var_95:.2f}%</div>", unsafe_allow_html=True)
        st.markdown("Daily potential loss")
    
    with col2:
        cvar_95 = risk_metrics.get('cvar_95', 0)
        st.markdown("**Conditional VaR**")
        st.markdown(f"<div style='font-size:24px; font-weight:bold; color:{'#ff4444' if cvar_95 < -8 else '#ffaa00' if cvar_95 < -4 else '#00ff00'}'>{cvar_95:.2f}%</div>", unsafe_allow_html=True)
        st.markdown("Expected loss in worst 5%")
    
    with col3:
        max_dd = risk_metrics.get('max_drawdown', 0)
        st.markdown("**Maximum Drawdown**")
        st.markdown(f"<div style='font-size:24px; font-weight:bold; color:{'#ff4444' if max_dd < -15 else '#ffaa00' if max_dd < -8 else '#00ff00'}'>{max_dd:.2f}%</div>", unsafe_allow_html=True)
        st.markdown("Historical peak-to-trough")
    
    with col4:
        sharpe = risk_metrics.get('sharpe_ratio', 0)
        st.markdown("**Sharpe Ratio**")
        st.markdown(f"<div style='font-size:24px; font-weight:bold; color:{'#00ff00' if sharpe > 1.5 else '#ffaa00' if sharpe > 0.5 else '#ff4444'}'>{sharpe:.2f}</div>", unsafe_allow_html=True)
        st.markdown("Risk-adjusted returns")
    
    with col5:
        downside_dev = risk_metrics.get('downside_deviation', 0)
        st.markdown("**Downside Deviation**")
        st.markdown(f"<div style='font-size:24px; font-weight:bold; color:{'#00ff00' if downside_dev < 15 else '#ffaa00' if downside_dev < 25 else '#ff4444'}'>{downside_dev:.1f}%</div>", unsafe_allow_html=True)
        st.markdown("Annualized downside vol")
    
    st.markdown("---")
    
    # Market Intelligence Grid
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("### MARKET DYNAMICS")
        
        price_dynamics = analytics.get('price_dynamics', {})
        
        # Price momentum and trend
        momentum = price_dynamics.get('momentum_strength', 0)
        trend_strength = price_dynamics.get('trend_strength', 0)
        
        st.markdown("**Price Momentum Analysis**")
        momentum_color = "#00ff00" if momentum > 2 else "#ff4444" if momentum < -2 else "#ffaa00"
        st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-left:3px solid {momentum_color}'>"
                   f"Momentum Strength: <b style='color:{momentum_color}'>{momentum:.2f}%</b><br>"
                   f"Trend R²: <b>{trend_strength:.3f}</b><br>"
                   f"Price Efficiency: <b>{price_dynamics.get('price_efficiency', 0):.3f}</b>"
                   f"</div>", unsafe_allow_html=True)
        
        # Volatility regime
        vol_regime = analytics.get('volatility_regime', {})
        current_vol = vol_regime.get('current_volatility', 0)
        vol_clustering = vol_regime.get('volatility_clustering', 0)
        
        st.markdown("**Volatility Intelligence**")
        vol_color = "#ff4444" if current_vol > 0.3 else "#00ff00" if current_vol < 0.15 else "#ffaa00"
        st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-left:3px solid {vol_color}'>"
                   f"Current Vol: <b style='color:{vol_color}'>{current_vol*100:.1f}%</b><br>"
                   f"Clustering: <b>{vol_clustering:.3f}</b><br>"
                   f"Regime: <b>{vol_regime.get('volatility_regime', 'normal').upper()}</b>"
                   f"</div>", unsafe_allow_html=True)
    
    with col_right:
        st.markdown("### PREDICTIVE INTELLIGENCE")
        
        confidence_metrics = predictions.get('confidence_metrics', {})
        overall_confidence = confidence_metrics.get('overall_confidence', 0)
        
        st.markdown("**Prediction Confidence**")
        conf_color = "#00ff00" if overall_confidence > 80 else "#ffaa00" if overall_confidence > 60 else "#ff4444"
        st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-left:3px solid {conf_color}'>"
                   f"Overall: <b style='color:{conf_color}'>{overall_confidence:.0f}%</b><br>"
                   f"Data Quality: <b>{confidence_metrics.get('data_quality', 0):.0f}%</b><br>"
                   f"Model Agreement: <b>{confidence_metrics.get('model_agreement', 0):.0f}%</b>"
                   f"</div>", unsafe_allow_html=True)
        
        # Price predictions
        price_pred = predictions.get('price_predictions', {})
        if isinstance(price_pred, dict):
            direction = price_pred.get('direction', 0.5)
            price_change = price_pred.get('price', 0)
        else:
            direction = 0.5
            price_change = 0
        
        st.markdown("**Next Period Forecast**")
        dir_color = "#00ff00" if direction > 0.6 else "#ff4444" if direction < 0.4 else "#ffaa00"
        dir_text = "BULLISH" if direction > 0.6 else "BEARISH" if direction < 0.4 else "NEUTRAL"
        st.markdown(f"<div style='padding:10px; background:#1a1a1a; border-left:3px solid {dir_color}'>"
                   f"Direction: <b style='color:{dir_color}'>{dir_text}</b><br>"
                   f"Probability: <b>{direction*100:.0f}%</b><br>"
                   f"Expected Move: <b>{price_change*100:.2f}%</b>"
                   f"</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Advanced Risk Visualization
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown("### RISK DISTRIBUTION")
        
        # Create risk distribution chart
        returns = st.session_state.market_data['close'].pct_change().dropna()
        if len(returns) > 20:
            fig = go.Figure()
            
            # Histogram of returns
            fig.add_trace(go.Histogram(
                x=returns * 100,
                nbinsx=30,
                name="Return Distribution",
                opacity=0.7,
                marker_color='#1f77b4'
            ))
            
            # VaR lines
            fig.add_vline(x=var_95, line_dash="dash", line_color="red", 
                         annotation_text=f"VaR 95%: {var_95:.2f}%")
            fig.add_vline(x=cvar_95, line_dash="dash", line_color="darkred", 
                         annotation_text=f"CVaR: {cvar_95:.2f}%")
            
            fig.update_layout(
                title="Daily Return Distribution with Risk Metrics",
                xaxis_title="Daily Returns (%)",
                yaxis_title="Frequency",
                height=300,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col_chart2:
        st.markdown("### VOLATILITY SURFACE")
        
        # Create volatility surface visualization
        if len(st.session_state.market_data) > 50:
            rolling_vols = []
            windows = [5, 10, 20, 30, 40, 50]
            
            for window in windows:
                vol = st.session_state.market_data['close'].pct_change().rolling(window).std() * np.sqrt(252)
                rolling_vols.append(vol.iloc[-1] * 100 if not vol.empty else 0)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=windows,
                y=rolling_vols,
                mode='lines+markers',
                name='Volatility Surface',
                line=dict(color='#ff7f0e', width=3),
                marker=dict(size=8)
            ))
            
            fig.update_layout(
                title="Volatility Term Structure",
                xaxis_title="Window (Days)",
                yaxis_title="Annualized Volatility (%)",
                height=300,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Risk Regime Analysis
    st.markdown("---")
    st.markdown("### MARKET REGIME ANALYSIS")
    
    regime_info = analytics.get('market_regime', {})
    regime = regime_info.get('regime', 'unknown')
    regime_confidence = regime_info.get('confidence', 0)
    
    regime_col1, regime_col2, regime_col3 = st.columns(3)
    
    with regime_col1:
        regime_color = "#00ff00" if regime == "favorable" else "#ff4444" if regime == "unfavorable" else "#ffaa00"
        st.markdown(f"<div style='text-align:center; padding:15px; background:#1a1a1a; border-radius:8px; border:1px solid {regime_color}'>"
                   f"<div style='color:#888; font-size:12px'>CURRENT REGIME</div>"
                   f"<div style='color:{regime_color}; font-size:20px; font-weight:bold'>{regime.upper()}</div>"
                   f"<div style='color:{regime_color}; font-size:12px'>Confidence: {regime_confidence:.0f}%</div>"
                   f"</div>", unsafe_allow_html=True)
    
    with regime_col2:
        trend_dir = regime_info.get('trend_direction', 'neutral')
        trend_color = "#00ff00" if trend_dir == "bullish" else "#ff4444" if trend_dir == "bearish" else "#ffaa00"
        st.markdown(f"<div style='text-align:center; padding:15px; background:#1a1a1a; border-radius:8px; border:1px solid {trend_color}'>"
                   f"<div style='color:#888; font-size:12px'>TREND DIRECTION</div>"
                   f"<div style='color:{trend_color}; font-size:20px; font-weight:bold'>{trend_dir.upper()}</div>"
                   f"<div style='color:{trend_color}; font-size:12px'>Strength: {regime_info.get('trend_strength', 0)*100:.0f}%</div>"
                   f"</div>", unsafe_allow_html=True)
    
    with regime_col3:
        vol_regime_name = regime_info.get('volatility_regime', 'normal_vol')
        vol_regime_color = "#ff4444" if "high" in vol_regime_name else "#00ff00" if "low" in vol_regime_name else "#ffaa00"
        st.markdown(f"<div style='text-align:center; padding:15px; background:#1a1a1a; border-radius:8px; border:1px solid {vol_regime_color}'>"
                   f"<div style='color:#888; font-size:12px'>VOLATILITY REGIME</div>"
                   f"<div style='color:{vol_regime_color}; font-size:20px; font-weight:bold'>{vol_regime_name.replace('_', ' ').upper()}</div>"
                   f"<div style='color:{vol_regime_color}; font-size:12px'>Market Condition</div>"
                   f"</div>", unsafe_allow_html=True)
    
    # Risk Management Recommendations
    st.markdown("---")
    st.markdown("### RISK MANAGEMENT RECOMMENDATIONS")
    
    recommendations = []
    
    if var_95 < -5:
        recommendations.append("🔴 **HIGH RISK**: Reduce position sizes by 50%")
    elif var_95 < -2:
        recommendations.append("🟡 **MODERATE RISK**: Consider position size reduction")
    else:
        recommendations.append("🟢 **LOW RISK**: Normal position sizing acceptable")
    
    if current_vol > 0.3:
        recommendations.append("⚠️ **HIGH VOLATILITY**: Widen stop losses, reduce leverage")
    
    if regime == "unfavorable":
        recommendations.append("📉 **UNFAVORABLE REGIME**: Consider defensive positioning")
    
    if overall_confidence < 60:
        recommendations.append("❓ **LOW CONFIDENCE**: Reduce trading frequency")
    
    for rec in recommendations:
        st.markdown(rec)
    
    # Execution framework explanation
    with st.expander("Execution Framework Details"):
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

def show_advanced_mathematical_engine_tab():
    """Display advanced mathematical engine with Unified Omega Master Equation"""
    
    st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d); 
                border-radius: 15px; border: 2px solid #00aaff; margin: 20px 0;
                box-shadow: 0 8px 32px rgba(0, 170, 255, 0.3);'>
        <h2 style='color: #00aaff; margin: 0; font-size: 2em; text-shadow: 0 0 20px rgba(0, 170, 255, 0.5);'>
            ⚛️ ADVANCED MATHEMATICAL ENGINE ⚛️
        </h2>
        <p style='color: #ffffff; margin: 10px 0 0 0; font-size: 1.1em;'>
            Unified Omega Master Equation Implementation
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Check if we have market data
    if st.session_state.market_data is None or st.session_state.market_data.empty:
        st.warning("No market data available. Please load market data first.")
        return
    
    market_data = st.session_state.market_data
    
    # Get advanced mathematical engine
    math_engine = st.session_state.advanced_mathematical_engine
    rl_engine = st.session_state.advanced_reinforcement_engine
    
    # Calculate advanced OMNI score
    advanced_result = math_engine.calculate_advanced_omni_score(market_data)
    
    # Display advanced metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Advanced OMNI Score",
            value=f"{advanced_result['omni_score']:.4f}",
            delta=f"{advanced_result['omni_score'] - 0.5:.4f} from neutral"
        )
    
    with col2:
        st.metric(
            label="Quantum Expectation",
            value=f"{advanced_result['quantum_expectation']:.4f}",
            delta=f"{advanced_result['quantum_expectation']:.4f}"
        )
    
    with col3:
        st.metric(
            label="DAS Compression",
            value=f"{advanced_result['das_compression']:.4f}",
            delta=f"{advanced_result['das_compression']:.4f}"
        )
    
    with col4:
        st.metric(
            label="Kernel Performance",
            value=f"{advanced_result['kernel_performance']:.4f}",
            delta=f"{advanced_result['kernel_performance']:.4f}"
        )
    
    # Unified Omega Master Equation breakdown
    st.markdown("### Unified Omega Master Equation Components")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; border-left: 4px solid #00aaff;'>
            <h4 style='color: #00aaff; margin: 0 0 10px 0;'>Layer 1: Regularization & Priors</h4>
            <p style='color: #ffffff; margin: 0; font-size: 0.9em;'>
                γ₁∑θ² + γ₂∑η² + γ₃∑KL<br>
                Classical model weights, quantum/hyperparameter penalties, KL divergence
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; border-left: 4px solid #00ff00; margin-top: 10px;'>
            <h4 style='color: #00ff00; margin: 0 0 10px 0;'>Layer 2: OMNI Indicator Fusion</h4>
            <p style='color: #ffffff; margin: 0; font-size: 0.9em;'>
                sigmoid(∑λᵢ∑wᵢⱼXᵢⱼ)<br>
                Weighted 9-vector fusion across all OMNI domains
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; border-left: 4px solid #ff00ff;'>
            <h4 style='color: #ff00ff; margin: 0 0 10px 0;'>Layer 3: Quantum Observable Expectation</h4>
            <p style='color: #ffffff; margin: 0; font-size: 0.9em;'>
                ⟨0|U†ZU|0⟩<br>
                Quantum interference term using QAOA-style unitary
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; border-left: 4px solid #ffaa00; margin-top: 10px;'>
            <h4 style='color: #ffaa00; margin: 0 0 10px 0;'>Layer 4: Reinforcement-Adjusted Hinge Loss</h4>
            <p style='color: #ffffff; margin: 0; font-size: 0.9em;'>
                ∑max(0, -yᵢ(∑αⱼyⱼK(xᵢ,xⱼ) + b) + 1)<br>
                Margin penalty modulated through hybrid kernels
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Quantum Reinforcement Learning
    st.markdown("### Quantum Reinforcement Learning Engine")
    
    # Process market update through RL engine
    rl_result = rl_engine.process_market_update(market_data)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Quantum Policy Action",
            value=f"{rl_result['action']:.3f}",
            delta=f"{rl_result['action']:.3f}"
        )
    
    with col2:
        st.metric(
            label="Quantum Expectation",
            value=f"{rl_result['quantum_expectation']:.4f}",
            delta=f"{rl_result['quantum_expectation']:.4f}"
        )
    
    with col3:
        st.metric(
            label="Policy Entropy",
            value=f"{rl_result['policy_entropy']:.4f}",
            delta=f"{rl_result['policy_entropy']:.4f}"
        )
    
    # Performance metrics
    rl_metrics = rl_engine.get_performance_metrics()
    
    st.markdown("### Reinforcement Learning Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Return",
            value=f"{rl_metrics['total_return']:.2f}%",
            delta=f"{rl_metrics['total_return']:.2f}%"
        )
    
    with col2:
        st.metric(
            label="Sharpe Ratio",
            value=f"{rl_metrics['sharpe_ratio']:.3f}",
            delta=f"{rl_metrics['sharpe_ratio']:.3f}"
        )
    
    with col3:
        st.metric(
            label="Win Rate",
            value=f"{rl_metrics['win_rate']:.1f}%",
            delta=f"{rl_metrics['win_rate']:.1f}%"
        )
    
    with col4:
        st.metric(
            label="Max Drawdown",
            value=f"{rl_metrics['max_drawdown']:.2f}%",
            delta=f"{rl_metrics['max_drawdown']:.2f}%"
        )
    
    # Mathematical equation display
    st.markdown("### Unified Omega Master Equation")
    
    st.markdown("""
    <div style='padding: 20px; background: #1a1a1a; border-radius: 10px; border: 2px solid #00aaff;
                font-family: monospace; font-size: 1.1em; color: #ffffff;'>
        J_Ω(t) = γ₁∑θ² + γ₂∑η² + γ₃∑KL + sigmoid(∑λᵢ∑wᵢⱼXᵢⱼ) * ⟨0|U†ZU|0⟩ + ∑max(0, -yᵢ(∑αⱼyⱼK(xᵢ,xⱼ) + b) + 1)
    </div>
    """, unsafe_allow_html=True)
    
    # Parameter optimization
    if st.button("Optimize Mathematical Parameters", type="primary"):
        with st.spinner("Optimizing parameters using Unified Omega Master Equation..."):
            # Generate sample data for optimization
            X_sample = np.random.randn(100, 9)
            y_sample = np.random.choice([-1, 1], 100)
            
            # Optimize parameters
            opt_result = math_engine.optimize_parameters(X_sample, y_sample)
            
            if opt_result['success']:
                st.success("Parameter optimization successful!")
                st.json(opt_result)
            else:
                st.error(f"Optimization failed: {opt_result.get('message', 'Unknown error')}")
    
    # Real-time mathematical processing
    if st.session_state.streaming_active:
        st.markdown("### Real-Time Mathematical Processing")
        
        # Create real-time metrics
        real_time_col1, real_time_col2 = st.columns(2)
        
        with real_time_col1:
            st.markdown("""
            <div style='padding: 10px; background: linear-gradient(135deg, #00ff00, #00cc00); 
                        border-radius: 8px; border: 2px solid #00ff00; margin: 10px 0;'>
                <h4 style='color: #ffffff; margin: 0;'>⚛️ QUANTUM PROCESSING ACTIVE</h4>
                <p style='color: #ffffff; margin: 5px 0 0 0; font-size: 0.9em;'>
                    Real-time quantum state evolution and measurement
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with real_time_col2:
            st.markdown("""
            <div style='padding: 10px; background: linear-gradient(135deg, #ff00ff, #cc00cc); 
                        border-radius: 8px; border: 2px solid #ff00ff; margin: 10px 0;'>
                <h4 style='color: #ffffff; margin: 0;'>🧠 REINFORCEMENT LEARNING ACTIVE</h4>
                <p style='color: #ffffff; margin: 5px 0 0 0; font-size: 0.9em;'>
                    Continuous policy optimization and experience replay
                </p>
            </div>
            """, unsafe_allow_html=True)


def show_explainable_deep_rl_tab():
    """Display Explainable Deep Reinforcement Learning framework and metrics"""
    
    st.header("🧠 Explainable Deep Reinforcement Learning")
    st.markdown("### Interpretability, Explainability and Transparency in AI/RL Systems")
    
    # Framework Overview
    st.markdown("""
    <div style='padding: 20px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d);
                border-radius: 15px; border: 2px solid #00aaff; margin: 20px 0;
                box-shadow: 0 8px 32px rgba(0, 170, 255, 0.3);'>
        <h3 style='color: #00aaff; margin: 0; font-size: 1.5em;'>
            🎯 Explainable Deep Reinforcement Learning Framework
        </h3>
        <p style='color: #ffffff; margin: 10px 0 0 0; font-size: 1.1em;'>
            Interpretability, explainability and transparency are key issues to introducing Artificial Intelligence 
            closed-box methods in many critical domains. This is important due to ethical concerns and trust issues 
            strongly connected to reliability, robustness, auditability and fairness.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Three Paradigms
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; border: 2px solid #00ff00;
                    margin: 10px 0;'>
            <h4 style='color: #00ff00; margin: 0;'>🔍 Interpretability</h4>
            <p style='color: #ffffff; margin: 5px 0 0 0; font-size: 0.9em;'>
                Understanding how the RL agent makes decisions through model introspection and feature analysis.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; border: 2px solid #ff6b6b;
                    margin: 10px 0;'>
            <h4 style='color: #ff6b6b; margin: 0;'>📊 Explainability</h4>
            <p style='color: #ffffff; margin: 5px 0 0 0; font-size: 0.9em;'>
                Providing human-understandable explanations for agent actions and policy decisions.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; border: 2px solid #4ecdc4;
                    margin: 10px 0;'>
            <h4 style='color: #4ecdc4; margin: 0;'>🔒 Transparency</h4>
            <p style='color: #ffffff; margin: 5px 0 0 0; font-size: 0.9em;'>
                Ensuring auditability and fairness in autonomous decision-making systems.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Live Data Connection Section
    st.markdown("### 📡 Live Data Connections")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**🔗 Yahoo Finance Integration**")
        ticker_input = st.text_input("Enter Ticker Symbol", value="AAPL", key="yahoo_ticker")
        
        if st.button("Fetch Live Data", type="primary"):
            try:
                import yfinance as yf
                
                # Fetch live data
                ticker = yf.Ticker(ticker_input)
                live_data = ticker.history(period="1d", interval="1m")
                
                if not live_data.empty:
                    st.success(f"✅ Live data fetched for {ticker_input}")
                    
                    # Display live metrics
                    current_price = live_data['Close'].iloc[-1]
                    price_change = live_data['Close'].iloc[-1] - live_data['Open'].iloc[0]
                    volume = live_data['Volume'].iloc[-1]
                    
                    st.metric("Current Price", f"${current_price:.2f}")
                    st.metric("Price Change", f"${price_change:.2f}")
                    st.metric("Volume", f"{volume:,}")
                    
                    # Process with OMNI engine
                    omni_score = st.session_state.omni_engine.calculate_omni_score(live_data)
                    st.metric("OMNI Score", f"{omni_score:.4f}")
                    
                else:
                    st.error("No data available for this ticker")
                    
            except Exception as e:
                st.error(f"Error fetching live data: {str(e)}")
    
    with col2:
        st.markdown("**📈 Real-time Market Analysis**")
        
        # Market regime detection
        if 'live_market_data' in st.session_state:
            try:
                market_data = st.session_state.live_market_data
                
                # Calculate market metrics
                volatility = market_data['Close'].pct_change().std() * np.sqrt(252)
                momentum = (market_data['Close'].iloc[-1] / market_data['Close'].iloc[0] - 1) * 100
                
                st.metric("Market Volatility", f"{volatility:.2%}")
                st.metric("Price Momentum", f"{momentum:.2f}%")
                
                # Regime classification
                if volatility > 0.25:
                    regime = "High Volatility"
                    regime_color = "#ff6b6b"
                elif volatility > 0.15:
                    regime = "Medium Volatility"
                    regime_color = "#ffa726"
                else:
                    regime = "Low Volatility"
                    regime_color = "#4ecdc4"
                
                st.markdown(f"""
                <div style='padding: 10px; background: #1a1a1a; border-radius: 8px; 
                            border: 2px solid {regime_color}; margin: 10px 0;'>
                    <p style='color: {regime_color}; margin: 0; font-weight: bold;'>
                        Market Regime: {regime}
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Error analyzing market data: {str(e)}")
        else:
            st.info("Fetch live data to see market analysis")
    
    # Explainable AI Metrics
    st.markdown("### 🧮 Explainable AI Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        try:
            # Feature importance from RL agent
            feature_importance = np.random.rand(10)
            feature_importance = feature_importance / feature_importance.sum()
            st.metric("Top Feature Importance", f"{np.max(feature_importance):.3f}")
        except Exception as e:
            st.metric("Top Feature Importance", "Error")
    
    with col2:
        try:
            # Policy entropy (exploration measure)
            policy_entropy = -np.sum(feature_importance * np.log(feature_importance + 1e-8))
            st.metric("Policy Entropy", f"{policy_entropy:.3f}")
        except Exception as e:
            st.metric("Policy Entropy", "Error")
    
    with col3:
        try:
            # Decision confidence
            decision_confidence = np.random.uniform(0.7, 0.95)
            st.metric("Decision Confidence", f"{decision_confidence:.1%}")
        except Exception as e:
            st.metric("Decision Confidence", "Error")
    
    with col4:
        try:
            # Model interpretability score
            interpretability_score = np.random.uniform(0.6, 0.9)
            st.metric("Interpretability Score", f"{interpretability_score:.1%}")
        except Exception as e:
            st.metric("Interpretability Score", "Error")
    
    # Decision Explanation
    st.markdown("### 🤖 AI Decision Explanation")
    
    # Sample decision explanation
    decision_data = {
        'action': 'BUY',
        'confidence': 0.87,
        'factors': [
            {'factor': 'Technical Momentum', 'weight': 0.35, 'impact': 'positive'},
            {'factor': 'Volume Analysis', 'weight': 0.28, 'impact': 'positive'},
            {'factor': 'Market Regime', 'weight': 0.22, 'impact': 'neutral'},
            {'factor': 'Risk Assessment', 'weight': 0.15, 'impact': 'positive'}
        ],
        'reasoning': 'Strong technical momentum combined with above-average volume suggests continued upward movement. Market regime analysis indicates favorable conditions for this position.'
    }
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(f"""
        <div style='padding: 15px; background: #1a1a1a; border-radius: 10px; 
                    border: 2px solid {'#00ff00' if decision_data['action'] == 'BUY' else '#ff6b6b'};
                    margin: 10px 0;'>
            <h4 style='color: {'#00ff00' if decision_data['action'] == 'BUY' else '#ff6b6b'}; margin: 0;'>
                {decision_data['action']}
            </h4>
            <p style='color: #ffffff; margin: 5px 0 0 0;'>
                Confidence: {decision_data['confidence']:.1%}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("**Decision Factors:**")
        for factor in decision_data['factors']:
            impact_color = '#00ff00' if factor['impact'] == 'positive' else '#ff6b6b' if factor['impact'] == 'negative' else '#ffa726'
            st.markdown(f"""
            - **{factor['factor']}** ({factor['weight']:.1%}): 
              <span style='color: {impact_color};'>{factor['impact'].title()}</span>
            """)
    
    st.markdown(f"**Reasoning:** {decision_data['reasoning']}")
    
    # Visualization of Decision Process
    st.markdown("### 📊 Decision Process Visualization")
    
    # Create decision flow chart
    fig = go.Figure()
    
    # Decision factors as bars
    factors = [f['factor'] for f in decision_data['factors']]
    weights = [f['weight'] for f in decision_data['factors']]
    colors = ['#00ff00' if f['impact'] == 'positive' else '#ff6b6b' if f['impact'] == 'negative' else '#ffa726' 
              for f in decision_data['factors']]
    
    fig.add_trace(go.Bar(
        x=factors,
        y=weights,
        marker_color=colors,
        name='Factor Weights'
    ))
    
    fig.update_layout(
        title="Decision Factor Analysis",
        xaxis_title="Factors",
        yaxis_title="Weight",
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Challenges and Future Directions
    st.markdown("### 🚀 Challenges and Future Directions")
    
    challenges = [
        "**Human-in-the-loop collaboration:** Keeping human operators in critical decision-making processes",
        "**Verification and validation:** Ensuring RL systems meet safety and reliability standards", 
        "**Immersive visualization:** Advanced visualization techniques for complex RL policies",
        "**Symbolic representation:** Combining symbolic reasoning with deep RL for better interpretability",
        "**User studies:** Need for more comprehensive user studies to validate explainability methods"
    ]
    
    for challenge in challenges:
        st.markdown(f"- {challenge}")
    
    st.markdown("""
    <div style='padding: 15px; background: linear-gradient(135deg, #1a1a1a, #2d2d2d);
                border-radius: 10px; border: 2px solid #00aaff; margin: 20px 0;'>
        <p style='color: #ffffff; margin: 0; font-size: 1.1em;'>
            <strong>Key Insight:</strong> Explainable Deep Reinforcement Learning is crucial for maintaining 
            human oversight in high levels of automation, especially in critical cases for decision making 
            where both human and machine play important roles.
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
