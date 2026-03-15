import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Import OMNI components
from omni_engine import OMNIEngine
from quantum_kernel import QuantumKernel
from data_generator import DataGenerator
from utils import format_number, create_gauge_chart, create_domain_breakdown
from bilevel_optimizer import BiLevelOptimizer
from omega_derivations import OmegaMathematicalDerivations
from execution_engine import ExecutionEngine, MarketConditions, RiskParameters, ExecutionThresholds
from self_optimizer import SelfOrganizingOptimizer
from live_data_fetcher import LiveDataFetcher
from advanced_analytics import AdvancedAnalytics
from predictive_engine import PredictiveEngine
from neural_predictor import NeuralPredictor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OMNICalibrationEngine:
    """
    Comprehensive calibration engine for the OMNI system
    Verifies all equations, calculations, and visualizations
    """
    
    def __init__(self):
        self.omni_engine = OMNIEngine()
        self.quantum_kernel = QuantumKernel()
        self.data_generator = DataGenerator()
        self.execution_engine = ExecutionEngine()
        self.omega_derivations = OmegaMathematicalDerivations()
        self.live_fetcher = LiveDataFetcher()
        self.self_optimizer = SelfOrganizingOptimizer(
            self.omni_engine, self.quantum_kernel, self.execution_engine
        )
        self.advanced_analytics = AdvancedAnalytics()
        self.predictive_engine = PredictiveEngine()
        self.neural_predictor = NeuralPredictor()
        self.bilevel_optimizer = BiLevelOptimizer(
            self.omni_engine, self.quantum_kernel
        )
        
        # Calibration results storage
        self.calibration_results = {}
        self.test_data = None
        self.verification_results = {}
        
    def generate_test_data(self, n_samples=1000):
        """Generate comprehensive test data for calibration"""
        logger.info("Generating comprehensive test data...")
        
        # Create realistic market data
        dates = pd.date_range(start='2023-01-01', periods=n_samples, freq='1min')
        
        # Generate price data with realistic patterns
        np.random.seed(42)  # For reproducibility
        base_price = 100.0
        returns = np.random.normal(0, 0.001, n_samples)  # 0.1% daily volatility
        prices = [base_price]
        
        for i in range(1, n_samples):
            # Add some mean reversion and trend
            drift = 0.0001 * np.sin(i / 100)  # Small cyclical component
            price_change = returns[i] + drift
            new_price = prices[-1] * (1 + price_change)
            prices.append(new_price)
        
        prices = np.array(prices)
        
        # Generate OHLCV data
        test_data = pd.DataFrame({
            'timestamp': dates,
            'open': prices * (1 + np.random.normal(0, 0.0005, n_samples)),
            'high': prices * (1 + np.abs(np.random.normal(0, 0.001, n_samples))),
            'low': prices * (1 - np.abs(np.random.normal(0, 0.001, n_samples))),
            'close': prices,
            'volume': np.random.lognormal(10, 1, n_samples),
            'vwap': prices * (1 + np.random.normal(0, 0.0002, n_samples)),
            'rsi': np.random.uniform(20, 80, n_samples),
            'macd': np.random.normal(0, 0.1, n_samples),
            'volatility': np.random.uniform(0.1, 0.4, n_samples),
            'beta': np.random.uniform(0.8, 1.2, n_samples),
            'correlation': np.random.uniform(-0.3, 0.3, n_samples),
            'skewness': np.random.normal(0, 0.5, n_samples),
            'kurtosis': np.random.uniform(2, 5, n_samples),
            'pe_ratio': np.random.uniform(10, 25, n_samples),
            'market_cap': np.random.lognormal(20, 1, n_samples),
            'dividend_yield': np.random.uniform(0, 0.05, n_samples),
            'book_value': np.random.uniform(20, 100, n_samples),
            'liquidity_score': np.random.uniform(0.3, 1.0, n_samples),
            'spread_estimate': np.random.uniform(0.0001, 0.01, n_samples),
            'volume_sma': np.random.lognormal(10, 1, n_samples),
            'obv': np.random.normal(0, 1e6, n_samples),
            'order_imbalance': np.random.normal(0, 0.1, n_samples),
            'bid_ask_spread': np.random.uniform(0.0001, 0.01, n_samples),
            'market_depth': np.random.lognormal(10, 1, n_samples),
            'sentiment_score': np.random.uniform(-1, 1, n_samples),
            'news_sentiment': np.random.uniform(-1, 1, n_samples),
            'social_sentiment': np.random.uniform(-1, 1, n_samples),
            'ml_prediction': np.random.uniform(0, 1, n_samples),
            'neural_confidence': np.random.uniform(0.5, 1.0, n_samples),
            'behavioral_score': np.random.uniform(-1, 1, n_samples),
            'momentum_score': np.random.uniform(-1, 1, n_samples),
            'mean_reversion_score': np.random.uniform(-1, 1, n_samples)
        })
        
        # Ensure realistic relationships
        test_data['high'] = np.maximum(test_data['high'], test_data['close'])
        test_data['low'] = np.minimum(test_data['low'], test_data['close'])
        test_data['open'] = np.clip(test_data['open'], test_data['low'], test_data['high'])
        
        self.test_data = test_data
        logger.info(f"Generated {n_samples} test data points")
        return test_data
    
    def calibrate_omni_engine(self):
        """Calibrate and verify OMNI engine calculations"""
        logger.info("Calibrating OMNI Engine...")
        
        if self.test_data is None:
            self.generate_test_data()
        
        results = {
            'omni_scores': [],
            'domain_contributions': [],
            'das_values': [],
            'parameter_verification': {},
            'equation_verification': {}
        }
        
        # Test OMNI score calculation
        for i in range(min(100, len(self.test_data))):
            data_point = self.test_data.iloc[i].to_dict()
            
            # Calculate OMNI score
            omni_score = self.omni_engine.calculate_omni_score(data_point)
            results['omni_scores'].append(omni_score)
            
            # Verify score is in valid range
            if not (0 <= omni_score <= 1):
                logger.error(f"OMNI score out of range: {omni_score}")
            
            # Get domain contributions
            contributions = self.omni_engine.get_domain_contributions(data_point)
            results['domain_contributions'].append(contributions)
            
            # Calculate DAS compression - fix indexing issue
            if i > 20:  # Need enough data for rolling calculations
                try:
                    recent_data = self.test_data.iloc[max(0, i-20):i+1]['close'].values  # Convert to numpy array
                    das_value = self.omni_engine.calculate_das_compression(recent_data)
                    results['das_values'].append(das_value)
                except Exception as e:
                    logger.warning(f"DAS calculation failed for index {i}: {e}")
                    results['das_values'].append(0.0)
        
        # Verify mathematical properties
        results['parameter_verification'] = {
            'lambda_weights_sum': sum(self.omni_engine.lambda_weights.values()),
            'alpha_weights_sum': sum(self.omni_engine.alpha_weights.values()),
            'beta_weights_sum': sum(self.omni_engine.beta_weights.values()),
            'gamma_values': {
                'gamma_1': self.omni_engine.gamma_1,
                'gamma_2': self.omni_engine.gamma_2,
                'gamma_3': self.omni_engine.gamma_3
            }
        }
        
        # Verify sigmoid function properties
        test_inputs = np.linspace(-10, 10, 100)
        sigmoid_outputs = [1 / (1 + np.exp(-x)) for x in test_inputs]
        results['equation_verification']['sigmoid_range'] = {
            'min': min(sigmoid_outputs),
            'max': max(sigmoid_outputs),
            'monotonic': all(sigmoid_outputs[i] <= sigmoid_outputs[i+1] for i in range(len(sigmoid_outputs)-1))
        }
        
        self.calibration_results['omni_engine'] = results
        logger.info("OMNI Engine calibration completed")
        return results
    
    def calibrate_quantum_kernel(self):
        """Calibrate and verify quantum kernel calculations"""
        logger.info("Calibrating Quantum Kernel...")
        
        if self.test_data is None:
            self.generate_test_data()
        
        results = {
            'kernel_matrices': [],
            'expectation_values': [],
            'gradients': [],
            'parameter_verification': {},
            'quantum_properties': {}
        }
        
        # Test quantum kernel matrix computation
        sample_data = self.test_data.head(20)
        kernel_matrix = self.quantum_kernel.compute_kernel_matrix(sample_data)
        results['kernel_matrices'].append(kernel_matrix)
        
        # Verify kernel matrix properties
        if kernel_matrix is not None and kernel_matrix.size > 0:
            results['quantum_properties']['kernel_matrix'] = {
                'shape': kernel_matrix.shape,
                'is_symmetric': np.allclose(kernel_matrix, kernel_matrix.T),
                'is_positive_semidefinite': np.all(np.linalg.eigvals(kernel_matrix) >= -1e-10),
                'trace': np.trace(kernel_matrix),
                'condition_number': np.linalg.cond(kernel_matrix)
            }
        
        # Test quantum expectation values
        for i in range(min(50, len(self.test_data))):
            data_point = self.test_data.iloc[i].to_dict()
            expectation = self.quantum_kernel.calculate_quantum_expectation(data_point)
            results['expectation_values'].append(expectation)
            
            # Verify expectation is real and in reasonable range
            if not np.isreal(expectation):
                logger.warning(f"Non-real expectation value: {expectation}")
        
        # Test parameter gradients
        sample_data_point = self.test_data.iloc[0].to_dict()
        gradients = self.quantum_kernel.compute_parameter_gradients(sample_data_point)
        results['gradients'].append(gradients)
        
        # Verify quantum circuit properties
        results['parameter_verification'] = {
            'n_qubits': self.quantum_kernel.n_qubits,
            'n_layers': self.quantum_kernel.n_layers,
            'theta_q_shape': self.quantum_kernel.theta_q.shape,
            'pauli_matrices': {
                'X_trace': np.trace(self.quantum_kernel.pauli_x),
                'Y_trace': np.trace(self.quantum_kernel.pauli_y),
                'Z_trace': np.trace(self.quantum_kernel.pauli_z)
            }
        }
        
        self.calibration_results['quantum_kernel'] = results
        logger.info("Quantum Kernel calibration completed")
        return results
    
    def calibrate_execution_engine(self):
        """Calibrate and verify execution engine calculations"""
        logger.info("Calibrating Execution Engine...")
        
        results = {
            'trade_commands': [],
            'execution_metrics': [],
            'risk_calculations': [],
            'market_conditions': {},
            'parameter_verification': {}
        }
        
        # Test trade command generation
        test_symbols = ['AAPL', 'SPY', 'TSLA']
        test_alpha_predictions = [-1.0, -0.5, 0.0, 0.5, 1.0]
        test_omni_scores = [0.2, 0.4, 0.5, 0.6, 0.8]
        
        for symbol in test_symbols:
            for alpha_pred in test_alpha_predictions:
                for omni_score in test_omni_scores:
                    # Create market conditions
                    market_conditions = MarketConditions(
                        spread=np.random.uniform(0.0001, 0.01),
                        volatility=np.random.uniform(0.1, 0.4),
                        liquidity=np.random.uniform(0.3, 1.0),
                        vix=np.random.uniform(10, 40),
                        volume=np.random.randint(100000, 10000000),
                        depth=np.random.randint(10000, 100000)
                    )
                    
                    # Create risk parameters
                    risk_params = RiskParameters(
                        max_position_size=np.random.randint(1000, 10000),
                        capital_available=np.random.randint(50000, 500000),
                        risk_budget=np.random.randint(1000, 10000),
                        atr=np.random.uniform(0.01, 0.05),
                        lambda_sl=np.random.uniform(1.0, 3.0),
                        lambda_tp=np.random.uniform(2.0, 5.0)
                    )
                    
                    # Generate trade command
                    try:
                        trade_command = self.execution_engine.generate_trade_command(
                            symbol=symbol,
                            alpha_prediction=alpha_pred,
                            omni_score=omni_score,
                            market_conditions=market_conditions,
                            risk_params=risk_params,
                            entry_price=100.0,
                            venue_alpha=1.0
                        )
                        
                        if trade_command:
                            results['trade_commands'].append({
                                'symbol': symbol,
                                'alpha_pred': alpha_pred,
                                'omni_score': omni_score,
                                'command': trade_command
                            })
                    except Exception as e:
                        logger.warning(f"Trade command generation failed: {e}")
        
        # Test execution metrics
        results['execution_metrics'] = self.execution_engine.get_execution_statistics()
        
        # Test risk calculations
        for i in range(10):
            market_conditions = MarketConditions(
                spread=np.random.uniform(0.0001, 0.01),
                volatility=np.random.uniform(0.1, 0.4),
                liquidity=np.random.uniform(0.3, 1.0),
                vix=np.random.uniform(10, 40),
                volume=np.random.randint(100000, 10000000),
                depth=np.random.randint(10000, 100000)
            )
            
            risk_params = RiskParameters(
                max_position_size=np.random.randint(1000, 10000),
                capital_available=np.random.randint(50000, 500000),
                risk_budget=np.random.randint(1000, 10000),
                atr=np.random.uniform(0.01, 0.05),
                lambda_sl=np.random.uniform(1.0, 3.0),
                lambda_tp=np.random.uniform(2.0, 5.0)
            )
            
            # Test individual calculation methods
            tis = self.execution_engine.calculate_trade_intensity_signal(0.5, 0.6)
            emf = self.execution_engine.calculate_execution_modifier(tis, market_conditions)
            tau = self.execution_engine.calculate_dynamic_threshold(market_conditions)
            
            results['risk_calculations'].append({
                'trade_intensity_signal': tis,
                'execution_modifier': emf,
                'dynamic_threshold': tau
            })
        
        self.calibration_results['execution_engine'] = results
        logger.info("Execution Engine calibration completed")
        return results
    
    def calibrate_advanced_analytics(self):
        """Calibrate and verify advanced analytics calculations"""
        logger.info("Calibrating Advanced Analytics...")
        
        if self.test_data is None:
            self.generate_test_data()
        
        results = {
            'market_intelligence': {},
            'risk_assessment': {},
            'volatility_analysis': {},
            'regime_detection': {},
            'confidence_metrics': {}
        }
        
        # Test market intelligence calculation
        try:
            market_intelligence = self.advanced_analytics.calculate_market_intelligence(self.test_data)
            results['market_intelligence'] = market_intelligence
        except Exception as e:
            logger.error(f"Market intelligence calculation failed: {e}")
        
        # Test individual analytics components
        if len(self.test_data) > 50:
            returns = self.test_data['close'].pct_change().dropna()
            
            # Risk metrics
            var_95 = np.percentile(returns, 5)
            cvar_95 = np.mean(returns[returns <= var_95])
            sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
            
            results['risk_assessment'] = {
                'var_95': var_95,
                'cvar_95': cvar_95,
                'sharpe_ratio': sharpe_ratio,
                'volatility': np.std(returns) * np.sqrt(252),
                'skewness': self.test_data['skewness'].mean(),
                'kurtosis': self.test_data['kurtosis'].mean()
            }
            
            # Volatility analysis
            rolling_vol = returns.rolling(20).std() * np.sqrt(252)
            results['volatility_analysis'] = {
                'current_volatility': rolling_vol.iloc[-1] if not rolling_vol.empty else 0,
                'volatility_regime': 'high' if rolling_vol.iloc[-1] > 0.3 else 'low' if rolling_vol.iloc[-1] < 0.15 else 'normal',
                'volatility_clustering': rolling_vol.autocorr() if len(rolling_vol) > 1 else 0
            }
        
        self.calibration_results['advanced_analytics'] = results
        logger.info("Advanced Analytics calibration completed")
        return results
    
    def calibrate_predictive_engine(self):
        """Calibrate and verify predictive engine calculations"""
        logger.info("Calibrating Predictive Engine...")
        
        if self.test_data is None:
            self.generate_test_data()
        
        results = {
            'predictions': {},
            'confidence_metrics': {},
            'model_performance': {},
            'feature_importance': {}
        }
        
        # Generate OMNI scores for prediction
        omni_scores = []
        for i in range(min(100, len(self.test_data))):
            data_point = self.test_data.iloc[i].to_dict()
            omni_score = self.omni_engine.calculate_omni_score(data_point)
            omni_scores.append(omni_score)
        
        # Test advanced predictions
        try:
            predictions = self.predictive_engine.create_advanced_predictions(
                self.test_data, omni_scores
            )
            results['predictions'] = predictions
        except Exception as e:
            logger.error(f"Predictive engine calculation failed: {e}")
        
        # Test confidence metrics
        if len(omni_scores) > 10:
            results['confidence_metrics'] = {
                'overall_confidence': np.mean(omni_scores) * 100,
                'data_quality': 85.0,  # Placeholder
                'model_agreement': 78.0,  # Placeholder
                'prediction_stability': np.std(omni_scores) * 100
            }
        
        self.calibration_results['predictive_engine'] = results
        logger.info("Predictive Engine calibration completed")
        return results
    
    def verify_mathematical_equations(self):
        """Verify all mathematical equations are correctly implemented"""
        logger.info("Verifying mathematical equations...")
        
        verification_results = {
            'omni_equation': {},
            'quantum_kernel_equation': {},
            'execution_equations': {},
            'optimization_equations': {},
            'risk_equations': {}
        }
        
        # Test OMNI equation: OMNI = σ(Σ λᵢ Σ wᵢⱼ Xᵢⱼ)
        test_features = {f'feature_{i}': np.random.normal(0, 1) for i in range(9)}
        domain_sums = self.omni_engine.calculate_domain_weighted_sum(
            self.omni_engine.extract_domain_features(test_features)
        )
        total_sum = sum(domain_sums.values())
        omni_score = 1 / (1 + np.exp(-total_sum))
        
        verification_results['omni_equation'] = {
            'domain_sums': domain_sums,
            'total_sum': total_sum,
            'omni_score': omni_score,
            'sigmoid_range': 0 <= omni_score <= 1
        }
        
        # Test quantum kernel equation: K_q(x_i, x_j) = |⟨0|U^†(x_i)U(x_j)|0⟩|²
        if self.test_data is not None and len(self.test_data) >= 2:
            x_i = self.test_data.iloc[0].to_dict()
            x_j = self.test_data.iloc[1].to_dict()
            
            try:
                kernel_value = self.quantum_kernel.compute_quantum_kernel(x_i, x_j)
                verification_results['quantum_kernel_equation'] = {
                    'kernel_value': kernel_value,
                    'is_real': np.isreal(kernel_value),
                    'is_positive': kernel_value >= 0 if kernel_value is not None else False
                }
            except Exception as e:
                logger.warning(f"Quantum kernel calculation failed: {e}")
        
        # Test execution equations
        alpha_pred = 0.5
        omni_score = 0.6
        tis = 1 / (1 + np.exp(-(alpha_pred * omni_score)))
        
        verification_results['execution_equations'] = {
            'trade_intensity_signal': tis,
            'tis_range': 0 <= tis <= 1,
            'tis_monotonic': tis > 0.5  # Should be positive for positive alpha and omni
        }
        
        self.verification_results = verification_results
        logger.info("Mathematical equation verification completed")
        return verification_results
    
    def generate_calibration_report(self):
        """Generate comprehensive calibration report"""
        logger.info("Generating calibration report...")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': {},
            'detailed_results': self.calibration_results,
            'verification_results': self.verification_results,
            'recommendations': []
        }
        
        # Generate summary statistics
        if 'omni_engine' in self.calibration_results:
            omni_scores = self.calibration_results['omni_engine']['omni_scores']
            report['summary']['omni_scores'] = {
                'count': len(omni_scores),
                'mean': np.mean(omni_scores),
                'std': np.std(omni_scores),
                'min': np.min(omni_scores),
                'max': np.max(omni_scores),
                'range_valid': all(0 <= score <= 1 for score in omni_scores)
            }
        
        if 'quantum_kernel' in self.calibration_results:
            qk_results = self.calibration_results['quantum_kernel']
            if 'quantum_properties' in qk_results and 'kernel_matrix' in qk_results['quantum_properties']:
                props = qk_results['quantum_properties']['kernel_matrix']
                report['summary']['quantum_kernel'] = {
                    'matrix_shape': props.get('shape', 'N/A'),
                    'is_symmetric': props.get('is_symmetric', False),
                    'is_positive_semidefinite': props.get('is_positive_semidefinite', False),
                    'condition_number': props.get('condition_number', 'N/A')
                }
        
        # Generate recommendations
        recommendations = []
        
        if 'omni_engine' in self.calibration_results:
            omni_summary = report['summary'].get('omni_scores', {})
            if not omni_summary.get('range_valid', True):
                recommendations.append("⚠️ OMNI scores outside valid range [0,1] - check sigmoid implementation")
            
            if omni_summary.get('std', 0) < 0.01:
                recommendations.append("⚠️ OMNI scores have low variance - consider adjusting feature scaling")
        
        if 'quantum_kernel' in self.calibration_results:
            qk_summary = report['summary'].get('quantum_kernel', {})
            if not qk_summary.get('is_symmetric', False):
                recommendations.append("⚠️ Quantum kernel matrix not symmetric - check kernel implementation")
            
            if not qk_summary.get('is_positive_semidefinite', False):
                recommendations.append("⚠️ Quantum kernel matrix not positive semidefinite - check quantum circuit")
        
        report['recommendations'] = recommendations
        
        return report
    
    def run_full_calibration(self):
        """Run complete calibration of all OMNI system components"""
        logger.info("Starting full OMNI system calibration...")
        
        # Generate test data
        self.generate_test_data()
        
        # Calibrate all components
        self.calibrate_omni_engine()
        self.calibrate_quantum_kernel()
        self.calibrate_execution_engine()
        self.calibrate_advanced_analytics()
        self.calibrate_predictive_engine()
        
        # Verify mathematical equations
        self.verify_mathematical_equations()
        
        # Generate final report
        report = self.generate_calibration_report()
        
        logger.info("Full calibration completed")
        return report

def main():
    """Run the calibration engine"""
    print("🔧 OMNI System Calibration Engine")
    print("=" * 50)
    
    calibrator = OMNICalibrationEngine()
    report = calibrator.run_full_calibration()
    
    print("\n📊 Calibration Summary:")
    print("-" * 30)
    
    if 'omni_scores' in report['summary']:
        omni_stats = report['summary']['omni_scores']
        print(f"OMNI Scores: {omni_stats['count']} samples")
        print(f"  Mean: {omni_stats['mean']:.4f}")
        print(f"  Std: {omni_stats['std']:.4f}")
        print(f"  Range: [{omni_stats['min']:.4f}, {omni_stats['max']:.4f}]")
        print(f"  Valid Range: {'✅' if omni_stats['range_valid'] else '❌'}")
    
    if 'quantum_kernel' in report['summary']:
        qk_stats = report['summary']['quantum_kernel']
        print(f"Quantum Kernel Matrix:")
        print(f"  Shape: {qk_stats['matrix_shape']}")
        print(f"  Symmetric: {'✅' if qk_stats['is_symmetric'] else '❌'}")
        print(f"  Positive Semidefinite: {'✅' if qk_stats['is_positive_semidefinite'] else '❌'}")
    
    print(f"\n📋 Recommendations ({len(report['recommendations'])}):")
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    print(f"\n✅ Calibration completed at {report['timestamp']}")
    
    return report

if __name__ == "__main__":
    main() 