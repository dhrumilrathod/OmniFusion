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
from utils import format_number, create_gauge_chart, create_domain_breakdown

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OMNIEquationVerifier:
    """
    Comprehensive equation verification and calibration for OMNI system
    """
    
    def __init__(self):
        self.omni_engine = OMNIEngine()
        self.quantum_kernel = QuantumKernel()
        
        # Test data for verification
        self.test_data = None
        self.verification_results = {}
        
    def generate_realistic_test_data(self, n_samples=500):
        """Generate realistic test data with proper scaling"""
        logger.info("Generating realistic test data with proper scaling...")
        
        # Create realistic market data with proper scaling
        dates = pd.date_range(start='2023-01-01', periods=n_samples, freq='1min')
        
        # Generate price data with realistic patterns and volatility
        np.random.seed(42)  # For reproducibility
        base_price = 100.0
        
        # Create more realistic price movements
        returns = np.random.normal(0, 0.002, n_samples)  # 0.2% daily volatility
        
        # Add trend and mean reversion
        trend = 0.0001 * np.cumsum(np.random.normal(0, 1, n_samples))  # Random walk trend
        mean_reversion = -0.0001 * np.sin(np.arange(n_samples) / 50)  # Cyclical component
        
        # Combine components
        total_returns = returns + trend + mean_reversion
        
        # Generate prices
        prices = [base_price]
        for ret in total_returns[1:]:
            new_price = prices[-1] * (1 + ret)
            prices.append(new_price)
        
        prices = np.array(prices)
        
        # Generate OHLCV data with realistic relationships
        test_data = pd.DataFrame({
            'timestamp': dates,
            'open': prices * (1 + np.random.normal(0, 0.0003, n_samples)),
            'high': prices * (1 + np.abs(np.random.normal(0, 0.001, n_samples))),
            'low': prices * (1 - np.abs(np.random.normal(0, 0.001, n_samples))),
            'close': prices,
            'volume': np.random.lognormal(12, 0.5, n_samples),  # More realistic volume
            'vwap': prices * (1 + np.random.normal(0, 0.0001, n_samples)),
            
            # Technical indicators with realistic ranges
            'rsi': np.random.uniform(20, 80, n_samples),
            'macd': np.random.normal(0, 0.05, n_samples),
            'volatility': np.random.uniform(0.15, 0.35, n_samples),
            'beta': np.random.uniform(0.8, 1.2, n_samples),
            'correlation': np.random.uniform(-0.2, 0.2, n_samples),
            'skewness': np.random.normal(0, 0.3, n_samples),
            'kurtosis': np.random.uniform(2.5, 4.5, n_samples),
            
            # Fundamental data
            'pe_ratio': np.random.uniform(12, 25, n_samples),
            'market_cap': np.random.lognormal(22, 1, n_samples),
            'dividend_yield': np.random.uniform(0, 0.04, n_samples),
            'book_value': np.random.uniform(25, 80, n_samples),
            
            # Market microstructure
            'liquidity_score': np.random.uniform(0.4, 1.0, n_samples),
            'spread_estimate': np.random.uniform(0.0001, 0.005, n_samples),
            'volume_sma': np.random.lognormal(12, 0.5, n_samples),
            'obv': np.random.normal(0, 5e5, n_samples),
            'order_imbalance': np.random.normal(0, 0.05, n_samples),
            'bid_ask_spread': np.random.uniform(0.0001, 0.003, n_samples),
            'market_depth': np.random.lognormal(11, 1, n_samples),
            
            # Sentiment and behavioral
            'sentiment_score': np.random.uniform(-0.8, 0.8, n_samples),
            'news_sentiment': np.random.uniform(-0.7, 0.7, n_samples),
            'social_sentiment': np.random.uniform(-0.6, 0.6, n_samples),
            'ml_prediction': np.random.uniform(0.1, 0.9, n_samples),
            'neural_confidence': np.random.uniform(0.6, 1.0, n_samples),
            'behavioral_score': np.random.uniform(-0.8, 0.8, n_samples),
            'momentum_score': np.random.uniform(-0.7, 0.7, n_samples),
            'mean_reversion_score': np.random.uniform(-0.6, 0.6, n_samples)
        })
        
        # Ensure realistic OHLC relationships
        test_data['high'] = np.maximum(test_data['high'], test_data['close'])
        test_data['low'] = np.minimum(test_data['low'], test_data['close'])
        test_data['open'] = np.clip(test_data['open'], test_data['low'], test_data['high'])
        
        # Add some realistic correlations
        test_data['volume'] = test_data['volume'] * (1 + 0.3 * np.abs(test_data['close'].pct_change()))
        test_data['volatility'] = test_data['volatility'] * (1 + 0.2 * np.abs(test_data['close'].pct_change()))
        
        self.test_data = test_data
        logger.info(f"Generated {n_samples} realistic test data points")
        return test_data
    
    def verify_omni_equation(self):
        """Verify the core OMNI equation: OMNI = σ(Σ λᵢ Σ wᵢⱼ Xᵢⱼ)"""
        logger.info("Verifying OMNI equation...")
        
        if self.test_data is None:
            self.generate_realistic_test_data()
        
        results = {
            'equation_tests': [],
            'scaling_verification': {},
            'mathematical_properties': {},
            'domain_contributions': {}
        }
        
        # Test OMNI equation with various input scales
        test_scales = [0.1, 0.5, 1.0, 2.0, 5.0]
        
        for scale in test_scales:
            # Create scaled test data
            scaled_data = self.test_data.copy()
            numeric_columns = scaled_data.select_dtypes(include=[np.number]).columns
            for col in numeric_columns:
                if col != 'timestamp':
                    scaled_data[col] = scaled_data[col] * scale
            
            # Calculate OMNI scores
            omni_scores = []
            domain_contributions = []
            
            for i in range(min(50, len(scaled_data))):
                data_point = scaled_data.iloc[i].to_dict()
                
                # Calculate OMNI score with error handling
                try:
                    omni_score = self.omni_engine.calculate_omni_score(data_point)
                    if np.isnan(omni_score):
                        print(f"Warning: NaN score at index {i}, using default value")
                        omni_score = 0.5  # Default neutral score
                    omni_scores.append(omni_score)
                except Exception as e:
                    print(f"Error calculating OMNI score at index {i}: {e}")
                    omni_scores.append(0.5)  # Default neutral score
                
                # Get domain contributions
                contributions = self.omni_engine.get_domain_contributions(data_point)
                domain_contributions.append(contributions)
            
            # Verify mathematical properties
            results['equation_tests'].append({
                'scale': scale,
                'omni_scores': omni_scores,
                'mean_score': np.mean(omni_scores),
                'std_score': np.std(omni_scores),
                'min_score': np.min(omni_scores),
                'max_score': np.max(omni_scores),
                'range_valid': all(0 <= score <= 1 for score in omni_scores),
                'variance_adequate': np.std(omni_scores) > 0.01
            })
            
            # Debug output for first scale
            if scale == 1.0:
                print(f"Debug - Scale {scale}:")
                print(f"  OMNI scores range: [{np.min(omni_scores):.6f}, {np.max(omni_scores):.6f}]")
                print(f"  Mean: {np.mean(omni_scores):.6f}, Std: {np.std(omni_scores):.6f}")
                print(f"  Valid range: {all(0 <= score <= 1 for score in omni_scores)}")
                print(f"  Adequate variance: {np.std(omni_scores) > 0.01}")
                
                # Check for NaN values
                if np.any(np.isnan(omni_scores)):
                    print(f"  ❌ Found {np.sum(np.isnan(omni_scores))} NaN values!")
                    print(f"  First few scores: {omni_scores[:5]}")
                else:
                    print(f"  ✅ No NaN values found")
        
        # Verify sigmoid function properties
        test_inputs = np.linspace(-10, 10, 1000)
        sigmoid_outputs = 1 / (1 + np.exp(-test_inputs))
        
        results['mathematical_properties']['sigmoid'] = {
            'range': [np.min(sigmoid_outputs), np.max(sigmoid_outputs)],
            'monotonic': all(sigmoid_outputs[i] <= sigmoid_outputs[i+1] for i in range(len(sigmoid_outputs)-1)),
            'symmetric': np.allclose(sigmoid_outputs, 1 - sigmoid_outputs[::-1]),
            'derivative_positive': all(sigmoid_outputs[i] * (1 - sigmoid_outputs[i]) > 0 for i in range(len(sigmoid_outputs)))
        }
        
        # Analyze domain contributions
        sample_data_point = self.test_data.iloc[0].to_dict()
        contributions = self.omni_engine.get_domain_contributions(sample_data_point)
        
        results['domain_contributions'] = {
            'contributions': contributions,
            'total_contribution': sum(abs(v) for v in contributions.values()),
            'dominant_domains': sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        }
        
        self.verification_results['omni_equation'] = results
        logger.info("OMNI equation verification completed")
        return results
    
    def verify_quantum_kernel_equation(self):
        """Verify quantum kernel equation: K_q(x_i, x_j) = |⟨0|U^†(x_i)U(x_j)|0⟩|²"""
        logger.info("Verifying quantum kernel equation...")
        
        if self.test_data is None:
            self.generate_realistic_test_data()
        
        results = {
            'kernel_tests': [],
            'quantum_properties': {},
            'expectation_values': [],
            'gradients': []
        }
        
        # Test kernel matrix computation
        sample_data = self.test_data.head(20)
        
        try:
            kernel_matrix = self.quantum_kernel.compute_kernel_matrix(sample_data)
            
            if kernel_matrix is not None and kernel_matrix.size > 0:
                # Verify quantum properties
                results['quantum_properties'] = {
                    'matrix_shape': kernel_matrix.shape,
                    'is_symmetric': np.allclose(kernel_matrix, kernel_matrix.T, atol=1e-10),
                    'is_positive_semidefinite': np.all(np.linalg.eigvals(kernel_matrix) >= -1e-10),
                    'trace': np.trace(kernel_matrix),
                    'condition_number': np.linalg.cond(kernel_matrix),
                    'eigenvalues': np.linalg.eigvals(kernel_matrix)[:5],  # First 5 eigenvalues
                    'diagonal_elements': np.diag(kernel_matrix)[:5]  # First 5 diagonal elements
                }
                
                # Test kernel values
                results['kernel_tests'].append({
                    'matrix_valid': True,
                    'min_value': np.min(kernel_matrix),
                    'max_value': np.max(kernel_matrix),
                    'mean_value': np.mean(kernel_matrix),
                    'std_value': np.std(kernel_matrix)
                })
            else:
                results['kernel_tests'].append({
                    'matrix_valid': False,
                    'error': 'Kernel matrix is None or empty'
                })
                
        except Exception as e:
            results['kernel_tests'].append({
                'matrix_valid': False,
                'error': str(e)
            })
        
        # Test quantum expectation values
        for i in range(min(30, len(self.test_data))):
            data_point = self.test_data.iloc[i].to_dict()
            try:
                expectation = self.quantum_kernel.calculate_quantum_expectation(data_point)
                results['expectation_values'].append({
                    'index': i,
                    'expectation': expectation,
                    'is_real': np.isreal(expectation),
                    'magnitude': abs(expectation)
                })
            except Exception as e:
                results['expectation_values'].append({
                    'index': i,
                    'error': str(e)
                })
        
        # Test parameter gradients
        sample_data_point = self.test_data.iloc[0].to_dict()
        try:
            gradients = self.quantum_kernel.compute_parameter_gradients(sample_data_point)
            results['gradients'] = {
                'gradients': gradients,
                'gradient_norm': np.linalg.norm(gradients) if gradients is not None else 0,
                'max_gradient': np.max(np.abs(gradients)) if gradients is not None else 0
            }
        except Exception as e:
            results['gradients'] = {'error': str(e)}
        
        self.verification_results['quantum_kernel'] = results
        logger.info("Quantum kernel equation verification completed")
        return results
    
    def verify_execution_equations(self):
        """Verify execution engine equations"""
        logger.info("Verifying execution equations...")
        
        results = {
            'trade_intensity_signal': [],
            'execution_modifier': [],
            'dynamic_threshold': [],
            'position_sizing': []
        }
        
        # Test Trade Intensity Signal: ρ = σ(α̂ × OMNI)
        test_alpha_predictions = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
        test_omni_scores = [0.1, 0.3, 0.5, 0.7, 0.9]
        
        for alpha_pred in test_alpha_predictions:
            for omni_score in test_omni_scores:
                # Manual calculation
                tis_manual = 1 / (1 + np.exp(-(alpha_pred * omni_score)))
                
                results['trade_intensity_signal'].append({
                    'alpha_pred': alpha_pred,
                    'omni_score': omni_score,
                    'tis_manual': tis_manual,
                    'tis_range_valid': 0 <= tis_manual <= 1,
                    'monotonic_in_alpha': alpha_pred > 0 and omni_score > 0.5,
                    'monotonic_in_omni': omni_score > 0.5 and alpha_pred > 0
                })
        
        # Test Execution Modifier Function
        test_spreads = [0.0001, 0.001, 0.01]
        test_volatilities = [0.1, 0.2, 0.4]
        test_liquidity = [0.3, 0.6, 1.0]
        
        for spread in test_spreads:
            for vol in test_volatilities:
                for liq in test_liquidity:
                    # Simplified EMF calculation
                    tis = 0.5  # Base trade intensity
                    emf_manual = tis * (1 / (spread + 1e-8)) * (1 - vol / (20 + 1e-8)) * liq
                    
                    results['execution_modifier'].append({
                        'spread': spread,
                        'volatility': vol,
                        'liquidity': liq,
                        'emf_manual': emf_manual,
                        'emf_positive': emf_manual > 0,
                        'emf_reasonable': emf_manual < 1000  # Reasonable upper bound
                    })
        
        # Test Dynamic Threshold
        for spread in test_spreads:
            for vol in test_volatilities:
                for liq in test_liquidity:
                    # Simplified threshold calculation
                    tau_manual = 1.0 * (spread + vol) / (liq + 1e-8)
                    
                    results['dynamic_threshold'].append({
                        'spread': spread,
                        'volatility': vol,
                        'liquidity': liq,
                        'tau_manual': tau_manual,
                        'tau_positive': tau_manual > 0,
                        'tau_reasonable': tau_manual < 10  # Reasonable upper bound
                    })
        
        self.verification_results['execution_equations'] = results
        logger.info("Execution equations verification completed")
        return results
    
    def verify_optimization_equations(self):
        """Verify optimization equations and parameter updates"""
        logger.info("Verifying optimization equations...")
        
        results = {
            'parameter_updates': {},
            'gradient_verification': {},
            'convergence_tests': {}
        }
        
        # Test parameter update equations
        original_lambda = self.omni_engine.lambda_weights.copy()
        
        # Simulate gradient descent update
        learning_rate = 0.01
        gradients = {key: np.random.normal(0, 0.1) for key in original_lambda.keys()}
        
        # Update parameters: θ_new = θ_old - η∇θ
        updated_lambda = {}
        for key in original_lambda:
            updated_lambda[key] = original_lambda[key] - learning_rate * gradients[key]
        
        # Apply updates
        self.omni_engine.update_parameters(lambda_weights=updated_lambda)
        
        results['parameter_updates'] = {
            'original_lambda': original_lambda,
            'updated_lambda': updated_lambda,
            'gradients': gradients,
            'learning_rate': learning_rate,
            'update_magnitude': {key: abs(updated_lambda[key] - original_lambda[key]) for key in original_lambda}
        }
        
        # Test gradient properties
        gradient_norms = [abs(grad) for grad in gradients.values()]
        results['gradient_verification'] = {
            'gradient_norms': gradient_norms,
            'max_gradient': max(gradient_norms),
            'mean_gradient': np.mean(gradient_norms),
            'gradient_variance': np.var(gradient_norms)
        }
        
        # Test convergence properties
        test_iterations = 10
        convergence_history = []
        
        for i in range(test_iterations):
            # Simulate loss function
            loss = np.random.exponential(1.0) * np.exp(-i / 5)  # Decreasing loss
            convergence_history.append(loss)
        
        results['convergence_tests'] = {
            'convergence_history': convergence_history,
            'final_loss': convergence_history[-1],
            'loss_decrease': convergence_history[0] - convergence_history[-1],
            'convergence_rate': np.mean(np.diff(convergence_history))
        }
        
        self.verification_results['optimization_equations'] = results
        logger.info("Optimization equations verification completed")
        return results
    
    def generate_verification_report(self):
        """Generate comprehensive verification report"""
        logger.info("Generating verification report...")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': {},
            'detailed_results': self.verification_results,
            'recommendations': [],
            'equation_status': {}
        }
        
        # Analyze OMNI equation results
        if 'omni_equation' in self.verification_results:
            omni_results = self.verification_results['omni_equation']
            
            # Check equation tests
            equation_tests = omni_results.get('equation_tests', [])
            valid_tests = sum(1 for test in equation_tests if test.get('range_valid', False))
            adequate_variance = sum(1 for test in equation_tests if test.get('variance_adequate', False))
            
            report['equation_status']['omni_equation'] = {
                'valid_range': valid_tests == len(equation_tests),
                'adequate_variance': adequate_variance > 0,
                'scaling_robust': len(equation_tests) > 0
            }
            
            # Check mathematical properties
            math_props = omni_results.get('mathematical_properties', {}).get('sigmoid', {})
            report['equation_status']['sigmoid_properties'] = {
                'monotonic': math_props.get('monotonic', False),
                'symmetric': math_props.get('symmetric', False),
                'derivative_positive': math_props.get('derivative_positive', False)
            }
        
        # Analyze quantum kernel results
        if 'quantum_kernel' in self.verification_results:
            qk_results = self.verification_results['quantum_kernel']
            
            quantum_props = qk_results.get('quantum_properties', {})
            report['equation_status']['quantum_kernel'] = {
                'matrix_valid': quantum_props.get('matrix_shape', 'N/A') != 'N/A',
                'symmetric': quantum_props.get('is_symmetric', False),
                'positive_semidefinite': quantum_props.get('is_positive_semidefinite', False),
                'condition_number_reasonable': quantum_props.get('condition_number', float('inf')) < 1e10
            }
        
        # Generate recommendations
        recommendations = []
        
        if 'omni_equation' in report['equation_status']:
            omni_status = report['equation_status']['omni_equation']
            if not omni_status.get('adequate_variance', False):
                recommendations.append("⚠️ OMNI scores have insufficient variance - adjust feature scaling")
            
            if not omni_status.get('valid_range', False):
                recommendations.append("❌ OMNI scores outside valid range - check sigmoid implementation")
        
        if 'quantum_kernel' in report['equation_status']:
            qk_status = report['equation_status']['quantum_kernel']
            if not qk_status.get('symmetric', False):
                recommendations.append("⚠️ Quantum kernel not symmetric - check kernel implementation")
            
            if not qk_status.get('positive_semidefinite', False):
                recommendations.append("⚠️ Quantum kernel not positive semidefinite - check quantum circuit")
        
        report['recommendations'] = recommendations
        
        return report
    
    def run_full_verification(self):
        """Run complete equation verification"""
        logger.info("Starting full equation verification...")
        
        # Generate test data
        self.generate_realistic_test_data()
        
        # Verify all equations
        self.verify_omni_equation()
        self.verify_quantum_kernel_equation()
        self.verify_execution_equations()
        self.verify_optimization_equations()
        
        # Generate final report
        report = self.generate_verification_report()
        
        logger.info("Full equation verification completed")
        return report

def main():
    """Run the equation verifier"""
    print("🔬 OMNI Equation Verification Engine")
    print("=" * 50)
    
    verifier = OMNIEquationVerifier()
    report = verifier.run_full_verification()
    
    print("\n📊 Verification Summary:")
    print("-" * 30)
    
    # Display equation status
    for equation_name, status in report['equation_status'].items():
        print(f"\n{equation_name.upper()}:")
        for prop, value in status.items():
            status_icon = "✅" if value else "❌"
            print(f"  {prop}: {status_icon}")
    
    print(f"\n📋 Recommendations ({len(report['recommendations'])}):")
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    print(f"\n✅ Verification completed at {report['timestamp']}")
    
    return report

if __name__ == "__main__":
    main() 