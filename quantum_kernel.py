import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
import cmath

class QuantumKernel:
    """
    Quantum kernel implementation for the OMNI system
    Simplified quantum circuit simulation for kernel calculations
    """
    
    def __init__(self, n_qubits=4, n_layers=3):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.theta_q = np.random.uniform(0, 2*np.pi, n_layers * n_qubits)
        
        # Pauli matrices
        self.pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
        self.pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        self.pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
        self.identity = np.eye(2, dtype=complex)
        
    def rx_gate(self, theta):
        """RX rotation gate"""
        return np.array([
            [np.cos(theta/2), -1j*np.sin(theta/2)],
            [-1j*np.sin(theta/2), np.cos(theta/2)]
        ], dtype=complex)
    
    def ry_gate(self, theta):
        """RY rotation gate"""
        return np.array([
            [np.cos(theta/2), -np.sin(theta/2)],
            [np.sin(theta/2), np.cos(theta/2)]
        ], dtype=complex)
    
    def rz_gate(self, theta):
        """RZ rotation gate"""
        return np.array([
            [np.exp(-1j*theta/2), 0],
            [0, np.exp(1j*theta/2)]
        ], dtype=complex)
    
    def cnot_gate(self):
        """CNOT gate for 2 qubits"""
        return np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0]
        ], dtype=complex)
    
    def encode_data(self, x):
        """
        Encode classical data into quantum state
        
        Args:
            x: Classical data vector
            
        Returns:
            Encoded quantum parameters
        """
        # Simple encoding: map data features to rotation angles
        if isinstance(x, dict):
            # Extract numeric features from data dictionary
            features = []
            for key, value in x.items():
                if isinstance(value, (int, float)):
                    features.append(float(value))
                elif hasattr(value, 'timestamp'):  # Handle pandas Timestamp
                    features.append(float(value.timestamp()))
                elif str(type(value)).find('Timestamp') != -1:  # Handle any timestamp type
                    try:
                        features.append(float(value.timestamp()))
                    except:
                        features.append(0.0)
            
            if not features:
                features = [1.0] * self.n_qubits
            
            # Normalize and map to [0, 2π]
            features = np.array(features, dtype=float)[:self.n_qubits]
            if len(features) < self.n_qubits:
                features = np.pad(features, (0, self.n_qubits - len(features)), 'constant')
            
            # Normalize to reasonable range
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)
            encoded = np.pi * np.tanh(features)
            
        elif hasattr(x, 'values'):
            # Handle pandas Series
            numeric_values = []
            for value in x.values:
                if isinstance(value, (int, float)):
                    numeric_values.append(float(value))
                elif hasattr(value, 'timestamp'):  # Handle pandas Timestamp
                    numeric_values.append(float(value.timestamp()))
                elif str(type(value)).find('Timestamp') != -1:  # Handle any timestamp type
                    try:
                        numeric_values.append(float(value.timestamp()))
                    except:
                        numeric_values.append(0.0)
                else:
                    numeric_values.append(0.0)
                    
            x_arr = np.array(numeric_values, dtype=float)
            if len(x_arr) >= self.n_qubits:
                encoded = np.pi * np.tanh(x_arr[:self.n_qubits])
            else:
                encoded = np.pi * np.tanh(np.pad(x_arr, (0, self.n_qubits - len(x_arr)), 'constant'))
        else:
            # Handle array-like input
            try:
                x_arr = np.array(x, dtype=float).flatten()
                if len(x_arr) >= self.n_qubits:
                    encoded = np.pi * np.tanh(x_arr[:self.n_qubits])
                else:
                    encoded = np.pi * np.tanh(np.pad(x_arr, (0, self.n_qubits - len(x_arr)), 'constant'))
            except:
                # Fallback to default encoding
                encoded = np.pi * np.tanh(np.ones(self.n_qubits))
        
        return encoded
    
    def create_ansatz(self, params, data_encoding):
        """
        Create quantum ansatz circuit
        
        Args:
            params: Variational parameters
            data_encoding: Data encoding parameters
            
        Returns:
            Unitary matrix representing the circuit
        """
        # Start with identity
        unitary = np.eye(2**self.n_qubits, dtype=complex)
        
        # Data encoding layer
        for i in range(self.n_qubits):
            gate = self.ry_gate(data_encoding[i])
            # Apply gate to qubit i
            unitary = self._apply_single_gate(unitary, gate, i)
        
        # Variational layers
        param_idx = 0
        for layer in range(self.n_layers):
            # Rotation gates
            for i in range(self.n_qubits):
                if param_idx < len(params):
                    gate = self.ry_gate(params[param_idx])
                    unitary = self._apply_single_gate(unitary, gate, i)
                    param_idx += 1
            
            # Entangling gates (simplified)
            for i in range(self.n_qubits - 1):
                cnot = self._get_cnot_matrix(i, i+1)
                unitary = cnot @ unitary
        
        return unitary
    
    def _apply_single_gate(self, circuit_unitary, gate, target_qubit):
        """Apply single-qubit gate to circuit"""
        n = self.n_qubits
        
        # Create tensor product
        if target_qubit == 0:
            result = gate
        else:
            result = self.identity
        
        for i in range(1, n):
            if i == target_qubit:
                result = np.kron(result, gate)
            else:
                result = np.kron(result, self.identity)
        
        return result @ circuit_unitary
    
    def _get_cnot_matrix(self, control, target):
        """Get CNOT matrix for specific qubits"""
        n = self.n_qubits
        dim = 2**n
        cnot_full = np.eye(dim, dtype=complex)
        
        # Simplified CNOT application
        for i in range(dim):
            bin_i = format(i, f'0{n}b')
            if bin_i[control] == '1':
                # Flip target bit
                target_flipped = list(bin_i)
                target_flipped[target] = '1' if target_flipped[target] == '0' else '0'
                j = int(''.join(target_flipped), 2)
                if i != j:
                    cnot_full[i, i] = 0
                    cnot_full[j, j] = 0
                    cnot_full[i, j] = 1
                    cnot_full[j, i] = 1
        
        return cnot_full
    
    def compute_quantum_kernel(self, x_i, x_j):
        """
        Compute quantum kernel K_q(x_i, x_j)
        
        Args:
            x_i, x_j: Data points
            
        Returns:
            Quantum kernel value
        """
        # Encode data
        encoding_i = self.encode_data(x_i)
        encoding_j = self.encode_data(x_j)
        
        # Create circuits
        U_i = self.create_ansatz(self.theta_q, encoding_i)
        U_j = self.create_ansatz(self.theta_q, encoding_j)
        
        # Initial state |0⟩^⊗n
        zero_state = np.zeros(2**self.n_qubits, dtype=complex)
        zero_state[0] = 1.0
        
        # Compute overlap: |⟨0|U_i†U_j|0⟩|²
        state_i = U_i @ zero_state
        state_j = U_j @ zero_state
        
        # Fidelity (overlap squared)
        overlap = np.vdot(state_i, state_j)
        kernel_value = np.abs(overlap)**2
        
        return np.real(kernel_value)
    
    def compute_kernel_matrix(self, data):
        """
        Compute kernel matrix for dataset
        
        Args:
            data: Dataset (DataFrame or array)
            
        Returns:
            Kernel matrix
        """
        n_samples = len(data)
        kernel_matrix = np.zeros((n_samples, n_samples))
        
        for i in range(n_samples):
            for j in range(n_samples):
                if hasattr(data, 'iloc'):
                    x_i = data.iloc[i]
                    x_j = data.iloc[j]
                else:
                    x_i = data[i]
                    x_j = data[j]
                
                kernel_matrix[i, j] = self.compute_quantum_kernel(x_i, x_j)
        
        return kernel_matrix
    
    def calculate_quantum_expectation(self, data):
        """
        Calculate quantum expectation value ⟨Z_k⟩
        
        Args:
            data: Input data
            
        Returns:
            Expectation value
        """
        encoding = self.encode_data(data)
        U = self.create_ansatz(self.theta_q, encoding)
        
        # Initial state
        zero_state = np.zeros(2**self.n_qubits, dtype=complex)
        zero_state[0] = 1.0
        
        # Final state
        final_state = U @ zero_state
        
        # Expectation of Z operator on first qubit
        z_op = np.kron(self.pauli_z, np.eye(2**(self.n_qubits-1)))
        expectation = np.real(np.vdot(final_state, z_op @ final_state))
        
        return expectation
    
    def get_expectation_values(self, data):
        """Get expectation values for all observables"""
        encoding = self.encode_data(data)
        U = self.create_ansatz(self.theta_q, encoding)
        
        zero_state = np.zeros(2**self.n_qubits, dtype=complex)
        zero_state[0] = 1.0
        final_state = U @ zero_state
        
        expectations = {}
        
        # Single-qubit Z measurements
        for i in range(min(4, self.n_qubits)):  # Limit to 4 for display
            # Create Z operator for qubit i
            z_op = np.eye(1, dtype=complex)
            for j in range(self.n_qubits):
                if j == i:
                    z_op = np.kron(z_op, self.pauli_z)
                else:
                    z_op = np.kron(z_op, self.identity)
            
            expectation = np.real(np.vdot(final_state, z_op @ final_state))
            expectations[f'⟨Z_{i}⟩'] = expectation
        
        return expectations
    
    def compute_parameter_gradients(self, data, shift=np.pi/2):
        """
        Compute parameter gradients using parameter-shift rule
        
        Args:
            data: Input data
            shift: Shift amount for parameter-shift rule
            
        Returns:
            Array of gradients
        """
        gradients = []
        
        for i in range(len(self.theta_q)):
            # Forward shift
            theta_plus = self.theta_q.copy()
            theta_plus[i] += shift
            
            # Backward shift
            theta_minus = self.theta_q.copy()  
            theta_minus[i] -= shift
            
            # Calculate expectations
            encoding = self.encode_data(data)
            
            # Forward expectation
            U_plus = self.create_ansatz(theta_plus, encoding)
            zero_state = np.zeros(2**self.n_qubits, dtype=complex)
            zero_state[0] = 1.0
            final_state_plus = U_plus @ zero_state
            z_op = np.kron(self.pauli_z, np.eye(2**(self.n_qubits-1)))
            exp_plus = np.real(np.vdot(final_state_plus, z_op @ final_state_plus))
            
            # Backward expectation
            U_minus = self.create_ansatz(theta_minus, encoding)
            final_state_minus = U_minus @ zero_state
            exp_minus = np.real(np.vdot(final_state_minus, z_op @ final_state_minus))
            
            # Parameter-shift rule: ∂⟨H⟩/∂θ = (⟨H⟩+ - ⟨H⟩-) / 2
            gradient = (exp_plus - exp_minus) / 2
            gradients.append(gradient)
        
        return np.array(gradients)
    
    def optimize_parameters(self, data, target=None):
        """
        Optimize quantum parameters using classical optimizer
        
        Args:
            data: Training data
            target: Target values (optional)
            
        Returns:
            Optimized parameters
        """
        def objective(params):
            old_params = self.theta_q.copy()
            self.theta_q = params
            
            # Simple objective: maximize expectation value variance
            expectations = []
            for i in range(len(data)):
                exp_val = self.calculate_quantum_expectation(data.iloc[i] if hasattr(data, 'iloc') else data[i])
                expectations.append(exp_val)
            
            # Objective: maximize variance (diversity of outputs)
            variance = np.var(expectations)
            
            self.theta_q = old_params
            return -variance  # Minimize negative variance
        
        # Optimize
        result = minimize(
            objective,
            self.theta_q,
            method='BFGS',
            options={'maxiter': 100}
        )
        
        if result.success:
            self.theta_q = result.x
        
        return self.theta_q
