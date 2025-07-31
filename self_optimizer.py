"""
Self-Organizing Cognitive Optimizer
Implements autonomous parameter optimization with real-time adaptation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from scipy.optimize import minimize, differential_evolution
from scipy.stats import entropy
import threading
import time

logger = logging.getLogger(__name__)


@dataclass
class OptimizationState:
    """Current state of the self-organizing system"""
    lambda_weights: np.ndarray
    alpha_weights: np.ndarray
    beta_weights: np.ndarray
    performance_score: float
    volatility_regime: str
    market_state: str
    optimization_iteration: int
    timestamp: pd.Timestamp
    
    def to_dict(self) -> Dict:
        return {
            'lambda_weights': self.lambda_weights.tolist(),
            'alpha_weights': self.alpha_weights.tolist(),
            'beta_weights': self.beta_weights.tolist(),
            'performance_score': self.performance_score,
            'volatility_regime': self.volatility_regime,
            'market_state': self.market_state,
            'optimization_iteration': self.optimization_iteration,
            'timestamp': self.timestamp.isoformat()
        }


class SelfOrganizingOptimizer:
    """
    Self-organizing cognitive optimization engine that automatically
    adjusts all system parameters based on market conditions and performance
    """
    
    def __init__(self, omni_engine, quantum_kernel, execution_engine):
        self.omni_engine = omni_engine
        self.quantum_kernel = quantum_kernel
        self.execution_engine = execution_engine
        
        # Initialize with balanced weights
        self.current_state = OptimizationState(
            lambda_weights=np.ones(9) / 9,  # 9 domains equally weighted
            alpha_weights=np.array([0.4, 0.3, 0.3]),  # RBF, Quantum, DAS
            beta_weights=np.ones(5) / 5,  # 5 DAS components
            performance_score=0.0,
            volatility_regime='normal',
            market_state='neutral',
            optimization_iteration=0,
            timestamp=pd.Timestamp.now()
        )
        
        # Performance tracking
        self.performance_history = []
        self.market_regimes = []
        self.optimization_running = False
        self.optimization_thread = None
        
        # Cognitive parameters
        self.learning_rate = 0.01
        self.adaptation_speed = 0.1
        self.regime_detection_window = 50
        self.performance_window = 100
        
        # Constraints for optimization
        self.constraints = [
            {'type': 'eq', 'fun': lambda x: np.sum(x[:9]) - 1},  # Lambda sum = 1
            {'type': 'eq', 'fun': lambda x: np.sum(x[9:12]) - 1},  # Alpha sum = 1
            {'type': 'eq', 'fun': lambda x: np.sum(x[12:17]) - 1}  # Beta sum = 1
        ]
        
        # Bounds for all parameters
        self.bounds = [(0.01, 2.0) for _ in range(17)]  # All weights between 0.01 and 2.0
        
        logger.info("Self-Organizing Optimizer initialized")
    
    def detect_market_regime(self, market_data: pd.DataFrame) -> Tuple[str, str]:
        """
        Detect current market regime using statistical measures
        
        Returns:
            Tuple of (volatility_regime, market_state)
        """
        if len(market_data) < self.regime_detection_window:
            return 'normal', 'neutral'
        
        # Calculate volatility metrics
        returns = market_data['close'].pct_change().dropna()
        recent_returns = returns.tail(self.regime_detection_window)
        
        # Volatility regime detection
        volatility = recent_returns.std() * np.sqrt(252)  # Annualized
        std_annual = returns.std() * np.sqrt(252)
        volatility_percentile = (volatility - std_annual) / (std_annual + 1e-8)
        
        if volatility_percentile > 0.8:
            volatility_regime = 'high_volatility'
        elif volatility_percentile < 0.2:
            volatility_regime = 'low_volatility'
        else:
            volatility_regime = 'normal'
        
        # Market state detection (trend)
        sma_short = market_data['close'].rolling(20).mean().iloc[-1]
        sma_long = market_data['close'].rolling(50).mean().iloc[-1]
        current_price = market_data['close'].iloc[-1]
        
        if current_price > sma_short > sma_long:
            market_state = 'bullish'
        elif current_price < sma_short < sma_long:
            market_state = 'bearish'
        else:
            market_state = 'neutral'
        
        return volatility_regime, market_state
    
    def calculate_performance_score(self, predictions: List[float], actuals: List[float]) -> float:
        """
        Calculate performance score using multiple metrics
        """
        if len(predictions) == 0 or len(actuals) == 0:
            return 0.0
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # Directional accuracy
        pred_direction = np.sign(predictions)
        actual_direction = np.sign(actuals)
        directional_accuracy = np.mean(pred_direction == actual_direction)
        
        # Magnitude correlation
        correlation = np.corrcoef(predictions, actuals)[0, 1] if len(predictions) > 1 else 0
        
        # Risk-adjusted returns
        returns = actuals * pred_direction
        returns_std = np.std(returns)
        sharpe_ratio = np.mean(returns) / (returns_std + 1e-8) if returns_std > 1e-8 else 0
        
        # Combined score
        performance_score = (
            0.4 * directional_accuracy +
            0.3 * max(0, correlation) +
            0.3 * min(1, max(0, sharpe_ratio / 3))
        )
        
        return performance_score
    
    def objective_function(self, params: np.ndarray, market_data: pd.DataFrame) -> float:
        """
        Objective function for parameter optimization
        Minimizes negative performance score
        """
        # Unpack parameters
        lambda_weights = params[:9]
        alpha_weights = params[9:12]
        beta_weights = params[12:17]
        
        # Normalize to ensure sum = 1
        lambda_weights = lambda_weights / lambda_weights.sum()
        alpha_weights = alpha_weights / alpha_weights.sum()
        beta_weights = beta_weights / beta_weights.sum()
        
        # Update engine parameters
        self.omni_engine.update_parameters(
            lambda_weights={f'lambda_{i+1}': w for i, w in enumerate(lambda_weights)},
            alpha_weights={f'alpha_{i+1}': w for i, w in enumerate(alpha_weights)},
            beta_weights={f'beta_{i+1}': w for i, w in enumerate(beta_weights)}
        )
        
        # Generate predictions for recent data
        predictions = []
        actuals = []
        
        window_size = min(50, len(market_data) - 1)
        for i in range(len(market_data) - window_size, len(market_data) - 1):
            # Get features for prediction
            features = self._extract_features(market_data.iloc[:i+1])
            
            # Calculate OMNI score
            omni_score = self.omni_engine.calculate_omni_score(features)
            
            # Predict next return
            prediction = (omni_score - 0.5) * 2  # Convert to [-1, 1]
            predictions.append(prediction)
            
            # Actual next return
            close_i = market_data['close'].iloc[i]
            actual = (market_data['close'].iloc[i+1] - close_i) / (close_i + 1e-8)
            actuals.append(actual)
        
        # Calculate performance
        performance = self.calculate_performance_score(predictions, actuals)
        
        # Add regularization to prevent extreme weights
        regularization = 0.01 * np.sum(params**2)
        
        # Return negative performance (we minimize)
        return -performance + regularization
    
    def _extract_features(self, market_data: pd.DataFrame) -> Dict[str, float]:
        """Extract features from market data for OMNI calculation"""
        if len(market_data) < 20:
            return {f'feature_{i}': 0.0 for i in range(9)}
        
        # Price action features
        returns = market_data['close'].pct_change()
        price_momentum = returns.rolling(20).mean().iloc[-1]
        price_volatility = returns.rolling(20).std().iloc[-1]
        
        # Volume features
        volume_mean = market_data['volume'].rolling(20).mean().iloc[-1]
        volume_ratio = market_data['volume'].iloc[-1] / (volume_mean + 1e-8)
        
        # Technical indicators
        rsi = market_data['rsi'].iloc[-1] if 'rsi' in market_data else 50
        macd = market_data['macd'].iloc[-1] if 'macd' in market_data else 0
        
        # Market microstructure
        spread = market_data['high'].iloc[-1] - market_data['low'].iloc[-1]
        
        features = {
            'feature_0': price_momentum * 100,  # Price action
            'feature_1': volume_ratio,  # Volume
            'feature_2': 0.5,  # Fundamentals (placeholder)
            'feature_3': price_volatility * 100,  # Quantitative
            'feature_4': 0.5,  # Order flow (placeholder)
            'feature_5': (rsi - 50) / 50,  # Sentiment
            'feature_6': 1 / (1 + spread),  # Liquidity
            'feature_7': macd,  # ML predictions
            'feature_8': 0.5  # Behavioral (placeholder)
        }
        
        return features
    
    def optimize_parameters(self, market_data: pd.DataFrame):
        """
        Run self-organizing optimization cycle
        """
        try:
            # Detect market regime
            volatility_regime, market_state = self.detect_market_regime(market_data)
            
            # Adjust optimization strategy based on regime
            if volatility_regime == 'high_volatility':
                method = 'L-BFGS-B'  # Faster convergence in volatile markets
                maxiter = 50
            else:
                method = 'SLSQP'  # More stable in normal conditions
                maxiter = 100
            
            # Current parameters as starting point
            x0 = np.concatenate([
                self.current_state.lambda_weights,
                self.current_state.alpha_weights,
                self.current_state.beta_weights
            ])
            
            # Run optimization
            result = minimize(
                fun=lambda x: self.objective_function(x, market_data),
                x0=x0,
                method=method,
                bounds=self.bounds,
                options={'maxiter': maxiter}
            )
            
            if result.success:
                # Extract optimized parameters
                lambda_weights = result.x[:9] / result.x[:9].sum()
                alpha_weights = result.x[9:12] / result.x[9:12].sum()
                beta_weights = result.x[12:17] / result.x[12:17].sum()
                
                # Calculate performance
                performance = -result.fun
                
                # Update state
                self.current_state = OptimizationState(
                    lambda_weights=lambda_weights,
                    alpha_weights=alpha_weights,
                    beta_weights=beta_weights,
                    performance_score=performance,
                    volatility_regime=volatility_regime,
                    market_state=market_state,
                    optimization_iteration=self.current_state.optimization_iteration + 1,
                    timestamp=pd.Timestamp.now()
                )
                
                # Store in history
                self.performance_history.append(self.current_state)
                
                logger.info(f"Optimization successful. Performance: {performance:.4f}, "
                          f"Regime: {volatility_regime}, State: {market_state}")
            else:
                logger.warning(f"Optimization failed: {result.message}")
                
        except Exception as e:
            logger.error(f"Error in optimization: {str(e)}")
    
    def start_continuous_optimization(self, market_data_callback, interval: int = 300):
        """
        Start continuous self-optimization in background
        
        Args:
            market_data_callback: Function that returns current market data
            interval: Optimization interval in seconds (default 5 minutes)
        """
        if self.optimization_running:
            logger.warning("Optimization already running")
            return
        
        self.optimization_running = True
        
        def optimization_loop():
            while self.optimization_running:
                try:
                    # Get latest market data
                    market_data = market_data_callback()
                    
                    if market_data is not None and len(market_data) > 50:
                        # Run optimization
                        self.optimize_parameters(market_data)
                        
                        # Apply optimized parameters
                        self.apply_current_parameters()
                    
                    # Wait for next cycle
                    time.sleep(interval)
                    
                except Exception as e:
                    logger.error(f"Error in optimization loop: {str(e)}")
                    time.sleep(30)  # Brief pause before retry
        
        self.optimization_thread = threading.Thread(target=optimization_loop, daemon=True)
        self.optimization_thread.start()
        logger.info("Continuous optimization started")
    
    def stop_continuous_optimization(self):
        """Stop continuous optimization"""
        self.optimization_running = False
        if self.optimization_thread:
            self.optimization_thread.join(timeout=5)
        logger.info("Continuous optimization stopped")
    
    def apply_current_parameters(self):
        """Apply current optimized parameters to all engines"""
        # Update OMNI engine
        self.omni_engine.update_parameters(
            lambda_weights={f'lambda_{i+1}': w for i, w in enumerate(self.current_state.lambda_weights)},
            alpha_weights={f'alpha_{i+1}': w for i, w in enumerate(self.current_state.alpha_weights)},
            beta_weights={f'beta_{i+1}': w for i, w in enumerate(self.current_state.beta_weights)}
        )
        
        # Adjust execution engine based on market regime
        if self.current_state.volatility_regime == 'high_volatility':
            self.execution_engine.thresholds.lambda_tau = 1.5  # Higher threshold
            self.execution_engine.thresholds.theta_urgency = 0.9  # More selective
        elif self.current_state.volatility_regime == 'low_volatility':
            self.execution_engine.thresholds.lambda_tau = 0.8  # Lower threshold
            self.execution_engine.thresholds.theta_urgency = 0.7  # More aggressive
        
        logger.info(f"Applied parameters for {self.current_state.market_state} market, "
                   f"{self.current_state.volatility_regime} volatility")
    
    def get_optimization_summary(self) -> Dict:
        """Get summary of current optimization state"""
        return {
            'current_state': self.current_state.to_dict(),
            'performance_history': [s.to_dict() for s in self.performance_history[-10:]],
            'optimization_running': self.optimization_running,
            'total_iterations': self.current_state.optimization_iteration,
            'average_performance': np.mean([s.performance_score for s in self.performance_history[-10:]])
                                 if self.performance_history else 0.0
        }
    
    def adaptive_learning(self, feedback: float):
        """
        Adaptive learning from execution feedback
        
        Args:
            feedback: Performance feedback (-1 to 1)
        """
        # Adjust learning rate based on feedback
        if feedback > 0:
            self.learning_rate *= 1.05  # Increase learning rate for positive feedback
        else:
            self.learning_rate *= 0.95  # Decrease for negative feedback
        
        # Keep learning rate in reasonable bounds
        self.learning_rate = np.clip(self.learning_rate, 0.001, 0.1)
        
        # Adjust parameters slightly based on feedback
        adjustment = self.learning_rate * feedback
        
        # Apply small adjustments to current weights
        self.current_state.lambda_weights += np.random.randn(9) * adjustment * 0.1
        self.current_state.lambda_weights = np.abs(self.current_state.lambda_weights)
        self.current_state.lambda_weights /= self.current_state.lambda_weights.sum()
        
        self.apply_current_parameters()
        
        logger.info(f"Adaptive learning applied. Feedback: {feedback:.3f}, "
                   f"New learning rate: {self.learning_rate:.4f}")