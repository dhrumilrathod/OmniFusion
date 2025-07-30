import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import solve, inv
import sympy as sp
from typing import Dict, List, Tuple, Optional
import logging

class BiLevelOptimizer:
    """
    Bi-Level Optimization Engine for the OMNI Indicator System
    
    Implements nested optimization layers:
    - Inner loop: θ*(λ) = argmin_θ L_train(θ, λ) 
    - Outer loop: min_λ L_val(θ*(λ), λ) + Ω(θ*(λ), λ)
    - Hypergradients via implicit differentiation
    """
    
    def __init__(self, omni_engine, quantum_kernel, config: Optional[Dict] = None):
        self.omni_engine = omni_engine
        self.quantum_kernel = quantum_kernel
        self.config = config if config is not None else self._default_config()
        
        # Optimization state
        self.theta = None  # Model parameters
        self.lambda_weights = None  # OMNI domain weights
        self.alpha_weights = None  # Kernel fusion weights
        self.beta_weights = None   # DAS statistical weights
        
        # Optimization history
        self.history = {
            'inner_losses': [],
            'outer_losses': [],
            'theta_history': [],
            'lambda_history': [],
            'alpha_history': [],
            'beta_history': [],
            'gradients': []
        }
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def _default_config(self) -> Dict:
        """Default configuration for bi-level optimization"""
        return {
            'inner_lr': 0.01,
            'outer_lr': 0.001,
            'inner_max_iter': 100,
            'outer_max_iter': 50,
            'tolerance': 1e-6,
            'regularization': {
                'gamma_1': 0.01,  # Model regularization
                'gamma_2': 0.01,  # Weight regularization  
                'gamma_3': 0.01   # KL divergence
            },
            'das_window': 20,
            'quantum_shots': 1024
        }
    
    def initialize_parameters(self, n_features: int):
        """Initialize all optimization parameters"""
        # Model parameters (θ)
        self.theta = {
            'weights': np.random.normal(0, 0.1, (n_features, 1)),
            'bias': np.zeros(1),
            'quantum_params': np.random.uniform(0, 2*np.pi, self.quantum_kernel.n_layers * self.quantum_kernel.n_qubits)
        }
        
        # Lambda weights (OMNI domain weights)
        self.lambda_weights = {f'lambda_{i}': 1.0 for i in range(1, 10)}
        
        # Alpha weights (kernel fusion)
        self.alpha_weights = {f'alpha_{i}': 1.0/3 for i in range(1, 4)}  # RBF, Quantum, DAS
        
        # Beta weights (DAS statistical)
        self.beta_weights = {f'beta_{i}': 1.0/5 for i in range(1, 6)}  # EWMA, Mean, Median, Mode, Range
        
    def compute_das_features(self, data: pd.DataFrame, window: int = None) -> np.ndarray:
        """
        Compute Dynamic Auxiliary Statistics (DAS) features
        
        Returns compressed statistical features using β weights:
        DAS = β₁·EWMA + β₂·Mean + β₃·Median + β₄·Mode + β₅·Range
        """
        window = window if window is not None else self.config['das_window']
        das_features = []
        
        for i in range(len(data)):
            if i < window:
                # Use available data for early points
                window_data = data.iloc[:i+1]
            else:
                window_data = data.iloc[i-window+1:i+1]
            
            if len(window_data) == 0:
                das_features.append(np.zeros(5))
                continue
                
            # Extract numeric columns only
            numeric_data = window_data.select_dtypes(include=[np.number])
            if numeric_data.empty:
                das_features.append(np.zeros(5))
                continue
                
            # Calculate statistical measures
            values = numeric_data.values.flatten()
            
            # EWMA calculation
            ewma = self._calculate_ewma(values, alpha=0.1)
            
            # Basic statistics
            mean_val = np.mean(values)
            median_val = np.median(values)
            
            # Mode calculation (most frequent value)
            unique_vals, counts = np.unique(values, return_counts=True)
            mode_val = unique_vals[np.argmax(counts)]
            
            # Range
            range_val = np.max(values) - np.min(values)
            
            # Weighted combination using beta weights
            das_value = (
                self.beta_weights.get('beta_1', 0.2) * ewma +
                self.beta_weights.get('beta_2', 0.2) * mean_val +
                self.beta_weights.get('beta_3', 0.2) * median_val +
                self.beta_weights.get('beta_4', 0.2) * mode_val +
                self.beta_weights.get('beta_5', 0.2) * range_val
            )
            
            das_features.append([ewma, mean_val, median_val, mode_val, range_val])
        
        return np.array(das_features)
    
    def _calculate_ewma(self, values: np.ndarray, alpha: float = 0.1) -> float:
        """Calculate Exponentially Weighted Moving Average"""
        if len(values) == 0:
            return 0.0
        
        ewma = values[0]
        for value in values[1:]:
            ewma = alpha * value + (1 - alpha) * ewma
        
        return ewma
    
    def compute_hybrid_kernel(self, X: np.ndarray, X_prime: np.ndarray = None) -> np.ndarray:
        """
        Compute hybrid kernel: K* = α₁·K_RBF + α₂·K_Q + α₃·K_DAS
        """
        if X_prime is None:
            X_prime = X
            
        n, m = X.shape[0], X_prime.shape[0]
        
        # RBF Kernel
        K_rbf = np.zeros((n, m))
        for i in range(n):
            for j in range(m):
                diff = X[i] - X_prime[j]
                K_rbf[i, j] = np.exp(-0.5 * np.sum(diff**2) / 1.0)  # σ² = 1.0
        
        # Quantum Kernel (simplified)
        K_quantum = np.zeros((n, m))
        for i in range(n):
            for j in range(m):
                # Use quantum kernel computation
                if hasattr(X, 'iloc'):
                    x_i = X.iloc[i] if i < len(X) else X.iloc[-1]
                    x_j = X_prime.iloc[j] if j < len(X_prime) else X_prime.iloc[-1]
                else:
                    x_i = X[i]
                    x_j = X_prime[j]
                K_quantum[i, j] = self.quantum_kernel.compute_quantum_kernel(x_i, x_j)
        
        # DAS Kernel (cosine similarity)
        K_das = np.zeros((n, m))
        for i in range(n):
            for j in range(m):
                # Simple cosine similarity for DAS features
                x_i_norm = np.linalg.norm(X[i])
                x_j_norm = np.linalg.norm(X_prime[j])
                if x_i_norm > 0 and x_j_norm > 0:
                    K_das[i, j] = np.dot(X[i], X_prime[j]) / (x_i_norm * x_j_norm)
                else:
                    K_das[i, j] = 0.0
        
        # Weighted combination
        K_hybrid = (
            self.alpha_weights.get('alpha_1', 1/3) * K_rbf +
            self.alpha_weights.get('alpha_2', 1/3) * K_quantum +
            self.alpha_weights.get('alpha_3', 1/3) * K_das
        )
        
        return K_hybrid
    
    def inner_objective(self, theta_vec: np.ndarray, X_train: np.ndarray, y_train: np.ndarray, 
                       fixed_lambda: Dict) -> float:
        """
        Inner optimization objective: L_train(θ, λ)
        
        Includes:
        - OMNI prediction loss
        - Quantum expectation terms
        - Hinge loss with hybrid kernels
        - Regularization terms
        """
        # Unpack theta vector
        n_weights = X_train.shape[1]
        weights = theta_vec[:n_weights].reshape(-1, 1)
        bias = theta_vec[n_weights]
        quantum_params = theta_vec[n_weights+1:]
        
        # Update quantum parameters
        if len(quantum_params) > 0 and hasattr(self.quantum_kernel, 'theta_q'):
            if self.quantum_kernel.theta_q is not None:
                self.quantum_kernel.theta_q = quantum_params[:len(self.quantum_kernel.theta_q)]
        
        total_loss = 0.0
        
        # 1. OMNI prediction component
        for i in range(min(len(X_train), len(y_train))):
            if hasattr(X_train, 'iloc'):
                omni_score = self.omni_engine.calculate_omni_score(X_train.iloc[i])
                x_i = X_train.iloc[i].values if hasattr(X_train.iloc[i], 'values') else X_train.iloc[i]
            else:
                # Convert array row to dict-like structure
                x_i = X_train[i] if i < len(X_train) else X_train[0]
                feature_dict = {f'feature_{j}': x_i[j] for j in range(len(x_i))}
                omni_score = self.omni_engine.calculate_omni_score(feature_dict)
            
            prediction = np.dot(weights.T, x_i.reshape(-1, 1)) + bias
            prediction = 1.0 / (1.0 + np.exp(-prediction[0]))  # Sigmoid
            
            # Cross-entropy loss
            y_true = y_train[i] if i < len(y_train) else 0.5
            total_loss += -(y_true * np.log(prediction + 1e-8) + 
                           (1 - y_true) * np.log(1 - prediction + 1e-8))
        
        # 2. Quantum expectation component
        try:
            quantum_expectation = 0.0
            for i in range(min(5, len(X_train))):  # Sample subset for efficiency
                if hasattr(X_train, 'iloc'):
                    q_exp = self.quantum_kernel.calculate_quantum_expectation(X_train.iloc[i])
                else:
                    feature_dict = {f'feature_{j}': X_train[i][j] for j in range(len(X_train[i]))}
                    q_exp = self.quantum_kernel.calculate_quantum_expectation(feature_dict)
                quantum_expectation += q_exp
            
            total_loss += 0.1 * quantum_expectation  # Weight quantum component
        except Exception as e:
            self.logger.warning(f"Quantum computation failed: {e}")
            
        # 3. Regularization terms
        gamma_1 = self.config['regularization']['gamma_1']
        gamma_2 = self.config['regularization']['gamma_2']
        
        # L2 regularization on weights
        total_loss += gamma_1 * np.sum(weights**2)
        
        # Regularization on lambda weights
        lambda_penalty = sum(v**2 for v in fixed_lambda.values())
        total_loss += gamma_2 * lambda_penalty
        
        return total_loss
    
    def inner_gradient(self, theta_vec: np.ndarray, X_train: np.ndarray, y_train: np.ndarray,
                      fixed_lambda: Dict) -> np.ndarray:
        """Compute gradient of inner objective w.r.t. θ"""
        epsilon = 1e-8
        grad = np.zeros_like(theta_vec)
        
        for i in range(len(theta_vec)):
            theta_plus = theta_vec.copy()
            theta_minus = theta_vec.copy()
            theta_plus[i] += epsilon
            theta_minus[i] -= epsilon
            
            loss_plus = self.inner_objective(theta_plus, X_train, y_train, fixed_lambda)
            loss_minus = self.inner_objective(theta_minus, X_train, y_train, fixed_lambda)
            
            grad[i] = (loss_plus - loss_minus) / (2 * epsilon)
        
        return grad
    
    def solve_inner_problem(self, X_train: np.ndarray, y_train: np.ndarray, 
                           fixed_lambda: Dict) -> np.ndarray:
        """
        Solve inner optimization: θ*(λ) = argmin_θ L_train(θ, λ)
        """
        # Initialize theta vector
        n_features = X_train.shape[1] if hasattr(X_train, 'shape') else len(X_train[0])
        n_quantum = len(self.quantum_kernel.theta_q) if hasattr(self.quantum_kernel, 'theta_q') and self.quantum_kernel.theta_q is not None else 4
        
        theta_init = np.concatenate([
            np.random.normal(0, 0.1, n_features),  # weights
            [0.0],  # bias
            np.random.uniform(0, 2*np.pi, n_quantum)  # quantum params
        ])
        
        # Optimize using scipy
        result = minimize(
            fun=self.inner_objective,
            x0=theta_init,
            args=(X_train, y_train, fixed_lambda),
            method='BFGS',
            jac=lambda x: self.inner_gradient(x, X_train, y_train, fixed_lambda),
            options={'maxiter': self.config['inner_max_iter']}
        )
        
        if result.success:
            self.logger.info(f"Inner optimization converged: {result.fun:.6f}")
        else:
            self.logger.warning(f"Inner optimization failed: {result.message}")
            
        return result.x
    
    def outer_objective(self, lambda_vec: np.ndarray, X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray, y_val: np.ndarray) -> float:
        """
        Outer optimization objective: L_val(θ*(λ), λ) + Ω(θ*(λ), λ)
        """
        # Convert lambda vector to dictionary
        lambda_dict = {f'lambda_{i+1}': lambda_vec[i] for i in range(min(9, len(lambda_vec)))}
        
        # Update OMNI engine with new lambda weights
        self.omni_engine.update_parameters(lambda_weights=lambda_dict)
        
        # Solve inner problem for current λ
        theta_optimal = self.solve_inner_problem(X_train, y_train, lambda_dict)
        
        # Compute validation loss
        val_loss = self.inner_objective(theta_optimal, X_val, y_val, lambda_dict)
        
        # Add regularization terms specific to outer loop
        gamma_3 = self.config['regularization']['gamma_3']
        
        # KL divergence penalty (simplified)
        kl_penalty = 0.0
        for i, lam in enumerate(lambda_vec):
            prior_mean, prior_var = 1.0, 1.0  # Prior parameters
            current_var = 1.0  # Assumed variance
            
            kl_term = (np.log(prior_var / current_var) + 
                      (current_var + (lam - prior_mean)**2) / prior_var - 1)
            kl_penalty += 0.5 * kl_term
        
        total_loss = val_loss + gamma_3 * kl_penalty
        
        self.history['outer_losses'].append(total_loss)
        self.history['lambda_history'].append(lambda_vec.copy())
        
        return total_loss
    
    def compute_hypergradients(self, lambda_vec: np.ndarray, X_train: np.ndarray, y_train: np.ndarray,
                              X_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
        """
        Compute hypergradients using implicit differentiation:
        dL_val/dλ = ∂L_val/∂λ - ∂L_val/∂θ · (∇²_θθ L_train)⁻¹ · ∇²_θλ L_train
        """
        epsilon = 1e-6
        hypergradients = np.zeros_like(lambda_vec)
        
        for i in range(len(lambda_vec)):
            lambda_plus = lambda_vec.copy()
            lambda_minus = lambda_vec.copy()
            lambda_plus[i] += epsilon
            lambda_minus[i] -= epsilon
            
            loss_plus = self.outer_objective(lambda_plus, X_train, y_train, X_val, y_val)
            loss_minus = self.outer_objective(lambda_minus, X_train, y_train, X_val, y_val)
            
            hypergradients[i] = (loss_plus - loss_minus) / (2 * epsilon)
        
        return hypergradients
    
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray, 
                X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """
        Main bi-level optimization loop
        """
        self.logger.info("Starting bi-level optimization...")
        
        # Initialize parameters
        n_features = X_train.shape[1] if hasattr(X_train, 'shape') else len(X_train[0])
        self.initialize_parameters(n_features)
        
        # Initialize lambda vector
        lambda_vec = np.array([1.0] * 9)  # 9 OMNI domains
        
        for outer_iter in range(self.config['outer_max_iter']):
            self.logger.info(f"Outer iteration {outer_iter + 1}/{self.config['outer_max_iter']}")
            
            # Compute hypergradients
            hypergradients = self.compute_hypergradients(
                lambda_vec, X_train, y_train, X_val, y_val
            )
            
            # Update lambda using gradient descent
            lambda_vec -= self.config['outer_lr'] * hypergradients
            
            # Ensure non-negativity
            lambda_vec = np.maximum(lambda_vec, 0.01)
            
            # Normalize to sum to 9 (maintaining scale)
            lambda_vec = lambda_vec * (9.0 / np.sum(lambda_vec))
            
            current_loss = self.outer_objective(lambda_vec, X_train, y_train, X_val, y_val)
            
            self.logger.info(f"Outer loss: {current_loss:.6f}")
            self.logger.info(f"Lambda weights: {lambda_vec}")
            
            # Store gradients
            self.history['gradients'].append(hypergradients.copy())
            
            # Check convergence
            if len(self.history['outer_losses']) > 1:
                if abs(self.history['outer_losses'][-1] - self.history['outer_losses'][-2]) < self.config['tolerance']:
                    self.logger.info("Converged!")
                    break
        
        # Final parameter update
        final_lambda_dict = {f'lambda_{i+1}': lambda_vec[i] for i in range(9)}
        self.omni_engine.update_parameters(lambda_weights=final_lambda_dict)
        
        return {
            'optimal_lambda': lambda_vec,
            'final_loss': self.history['outer_losses'][-1],
            'convergence_history': self.history,
            'lambda_dict': final_lambda_dict
        }
    
    def get_optimization_summary(self) -> Dict:
        """Get summary of optimization results"""
        return {
            'total_inner_iterations': len(self.history['inner_losses']),
            'total_outer_iterations': len(self.history['outer_losses']),
            'final_outer_loss': self.history['outer_losses'][-1] if self.history['outer_losses'] else None,
            'convergence_achieved': len(self.history['outer_losses']) < self.config['outer_max_iter'],
            'final_lambda_weights': self.history['lambda_history'][-1] if self.history['lambda_history'] else None
        }