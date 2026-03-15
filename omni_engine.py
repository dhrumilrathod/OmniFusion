import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import mode
from datetime import datetime, timedelta

class OMNIEngine:
    """
    Core OMNI Indicator calculation engine implementing the 9-domain fusion system
    """
    
    def __init__(self):
        self.lambda_weights = {f'lambda_{i}': 1.0 for i in range(1, 10)}
        self.alpha_weights = {f'alpha_{i}': 1.0 for i in range(1, 6)}
        self.beta_weights = {f'beta_{i}': 1.0 for i in range(1, 6)}
        self.gamma_1 = 0.01
        self.gamma_2 = 0.01
        self.gamma_3 = 0.01
        
        # Domain names for reference
        self.domain_names = [
            "Price Action", "Volume", "Fundamentals", "Quantitative",
            "Order Flow", "Sentiment", "Liquidity", "ML Predictions", "Behavioral"
        ]
        
    def update_parameters(self, lambda_weights=None, alpha_weights=None, 
                         beta_weights=None, gamma_1=None, gamma_2=None, gamma_3=None):
        """Update model parameters"""
        if lambda_weights:
            self.lambda_weights.update(lambda_weights)
        if alpha_weights:
            self.alpha_weights.update(alpha_weights)
        if beta_weights:
            self.beta_weights.update(beta_weights)
        if gamma_1 is not None:
            self.gamma_1 = gamma_1
        if gamma_2 is not None:
            self.gamma_2 = gamma_2
        if gamma_3 is not None:
            self.gamma_3 = gamma_3
    
    def get_parameters(self):
        """Get current parameters"""
        return {
            'lambda_weights': self.lambda_weights,
            'alpha_weights': self.alpha_weights,
            'beta_weights': self.beta_weights,
            'gamma_1': self.gamma_1,
            'gamma_2': self.gamma_2,
            'gamma_3': self.gamma_3
        }
    
    def extract_domain_features(self, data):
        """
        Extract features for each of the 9 intelligence domains with proper scaling
        
        Args:
            data: Dictionary or Series containing market data
            
        Returns:
            Dictionary with features for each domain
        """
        features = {}
        
        # Helper function to normalize features
        def normalize_feature(value, min_val, max_val, default=0.0):
            if value is None:
                return default
            # Normalize to [-1, 1] range
            normalized = 2 * (value - min_val) / (max_val - min_val) - 1
            return np.clip(normalized, -1, 1)
        
        # Domain 1: Price Action (normalized)
        close_price = data.get('close', 100.0)
        price_range = (data.get('high', close_price * 1.02) - data.get('low', close_price * 0.98)) / close_price
        price_change = (data.get('close', close_price) - data.get('open', close_price * 0.99)) / close_price
        
        features['domain_1'] = np.array([
            normalize_feature(close_price, 10, 1000),  # Price
            normalize_feature(price_range, 0, 0.1),    # Range
            normalize_feature(price_change, -0.1, 0.1), # Price change
            normalize_feature(data.get('rsi', 50.0), 20, 80),  # RSI
            normalize_feature(data.get('macd', 0.0), -0.2, 0.2)  # MACD
        ])
        
        # Domain 2: Volume (normalized)
        volume = data.get('volume', 1000000)
        features['domain_2'] = np.array([
            normalize_feature(np.log(volume), 10, 20),  # Log volume
            normalize_feature(data.get('vwap', close_price), 10, 1000),  # VWAP
            normalize_feature(np.log(data.get('volume_sma', volume)), 10, 20),  # Log volume SMA
            normalize_feature(data.get('obv', 0.0), -1e6, 1e6)  # OBV
        ])
        
        # Domain 3: Fundamentals (normalized)
        features['domain_3'] = np.array([
            normalize_feature(data.get('pe_ratio', 15.0), 5, 50),  # P/E ratio
            normalize_feature(np.log(data.get('market_cap', 1e9)), 20, 30),  # Log market cap
            normalize_feature(data.get('dividend_yield', 0.02), 0, 0.1),  # Dividend yield
            normalize_feature(data.get('book_value', 50.0), 10, 200)  # Book value
        ])
        
        # Domain 4: Quantitative (normalized)
        features['domain_4'] = np.array([
            normalize_feature(data.get('volatility', 0.2), 0.05, 0.5),  # Volatility
            normalize_feature(data.get('beta', 1.0), 0.5, 2.0),  # Beta
            normalize_feature(data.get('correlation', 0.5), -0.5, 0.5),  # Correlation
            normalize_feature(data.get('skewness', 0.0), -2, 2),  # Skewness
            normalize_feature(data.get('kurtosis', 3.0), 1, 10)  # Kurtosis
        ])
        
        # Domain 5: Order Flow (normalized)
        features['domain_5'] = np.array([
            normalize_feature(data.get('bid_ask_spread', 0.01), 0.0001, 0.1),  # Spread
            normalize_feature(data.get('order_imbalance', 0.0), -0.5, 0.5),  # Order imbalance
            normalize_feature(data.get('large_trades', 100), 0, 1000),  # Large trades
            normalize_feature(data.get('tick_direction', 0.0), -1, 1)  # Tick direction
        ])
        
        # Domain 6: Sentiment (normalized)
        features['domain_6'] = np.array([
            normalize_feature(data.get('sentiment_score', 0.5), -1, 1),  # Sentiment
            normalize_feature(data.get('news_sentiment', 0.0), -1, 1),  # News sentiment
            normalize_feature(data.get('social_mentions', 1000), 0, 10000),  # Social mentions
            normalize_feature(data.get('analyst_rating', 3.0), 1, 5)  # Analyst rating
        ])
        
        # Domain 7: Liquidity (normalized)
        features['domain_7'] = np.array([
            normalize_feature(data.get('liquidity_score', 0.7), 0, 1),  # Liquidity score
            normalize_feature(np.log(data.get('market_depth', 10000)), 8, 15),  # Log depth
            normalize_feature(data.get('turnover', 0.1), 0, 1),  # Turnover
            normalize_feature(data.get('spread_estimate', 0.001), 0.0001, 0.01)  # Impact cost
        ])
        
        # Domain 8: ML Predictions (normalized)
        features['domain_8'] = np.array([
            normalize_feature(data.get('ml_prediction', 0.5), 0, 1),  # ML prediction
            normalize_feature(data.get('neural_confidence', 0.8), 0, 1),  # Neural confidence
            normalize_feature(data.get('ensemble_score', 0.6), 0, 1),  # Ensemble score
            normalize_feature(data.get('prediction_confidence', 0.7), 0, 1)  # Prediction confidence
        ])
        
        # Domain 9: Behavioral (normalized)
        features['domain_9'] = np.array([
            normalize_feature(data.get('behavioral_score', 0.0), -1, 1),  # Behavioral score
            normalize_feature(data.get('momentum_score', 0.0), -1, 1),  # Momentum
            normalize_feature(data.get('mean_reversion_score', 0.0), -1, 1),  # Mean reversion
            normalize_feature(data.get('fear_greed_index', 50.0), 0, 100)  # Fear/Greed index
        ])
        
        return features
    
    def calculate_domain_weighted_sum(self, features):
        """
        Calculate weighted sum for each domain
        
        Args:
            features: Dictionary of domain features
            
        Returns:
            Dictionary of domain weighted sums
        """
        domain_sums = {}
        
        for i in range(1, 10):
            domain_key = f'domain_{i}'
            lambda_key = f'lambda_{i}'
            
            if domain_key in features:
                # Simple equal weighting within domain for now
                # In practice, these would be learned weights
                n_features = len(features[domain_key])
                w_ij = np.ones(n_features) / n_features
                
                # Calculate weighted sum: λ_i * Σ(w_ij * X_ij)
                domain_sums[domain_key] = (
                    self.lambda_weights[lambda_key] * 
                    np.sum(w_ij * features[domain_key])
                )
            else:
                domain_sums[domain_key] = 0.0
                
        return domain_sums
    
    def calculate_omni_score(self, data):
        """
        Calculate the OMNI indicator score using the sigmoid fusion
        
        Args:
            data: Market data point
            
        Returns:
            OMNI score (0 to 1)
        """
        # Extract features for all domains
        features = self.extract_domain_features(data)
        
        # Calculate domain weighted sums
        domain_sums = self.calculate_domain_weighted_sum(features)
        
        # Sum all domain contributions
        total_sum = sum(domain_sums.values())
        
        # Apply proper scaling to ensure sigmoid works correctly
        # Scale the total sum to a reasonable range for sigmoid
        scaled_sum = np.tanh(total_sum / 10.0)  # Scale down by factor of 10 for more variance
        
        # Apply sigmoid activation with proper scaling
        omni_score = expit(scaled_sum)
        
        return omni_score
    
    def get_domain_contributions(self, data):
        """Get individual domain contributions"""
        features = self.extract_domain_features(data)
        domain_sums = self.calculate_domain_weighted_sum(features)
        
        # Normalize contributions to show relative importance
        total = sum(abs(v) for v in domain_sums.values())
        if total > 0:
            normalized_contributions = {k: v/total for k, v in domain_sums.items()}
        else:
            normalized_contributions = {k: 0.0 for k in domain_sums.keys()}
            
        return normalized_contributions
    
    def calculate_das_compression(self, data_series):
        """
        Calculate Dynamic Auxiliary Statistics (DAS) compression
        
        Args:
            data_series: Time series data
            
        Returns:
            DAS compressed value
        """
        if len(data_series) < 2:
            return 0.0
            
        # Calculate statistical measures
        ewma = self._calculate_ewma(data_series, alpha=0.1)
        mean_val = np.mean(data_series)
        median_val = np.median(data_series)
        mode_val = self._calculate_mode(data_series)
        range_val = np.max(data_series) - np.min(data_series)
        
        # Apply beta weights
        das_value = (
            self.beta_weights['beta_1'] * ewma +
            self.beta_weights['beta_2'] * mean_val +
            self.beta_weights['beta_3'] * median_val +
            self.beta_weights['beta_4'] * mode_val +
            self.beta_weights['beta_5'] * range_val
        )
        
        return das_value
    
    def _calculate_ewma(self, data_series, alpha=0.1):
        """Calculate Exponentially Weighted Moving Average"""
        if len(data_series) == 0:
            return 0.0
        
        # Handle both pandas Series and numpy arrays
        if hasattr(data_series, 'iloc'):
            # Pandas Series
            ewma = data_series.iloc[0]
            for i in range(1, len(data_series)):
                value = data_series.iloc[i]
                ewma = alpha * value + (1 - alpha) * ewma
        else:
            # Numpy array or list
            ewma = data_series[0]
            for value in data_series[1:]:
                ewma = alpha * value + (1 - alpha) * ewma
        
        return ewma
    
    def _calculate_mode(self, data_series):
        """Calculate mode of data series"""
        try:
            mode_result = mode(data_series, keepdims=True)
            return float(mode_result.mode[0])
        except:
            return np.mean(data_series)
    
    def run_backtest(self, historical_data, lookback_window=20):
        """
        Run backtest on historical data
        
        Args:
            historical_data: DataFrame with historical market data
            lookback_window: Window for rolling calculations
            
        Returns:
            Dictionary with backtest results
        """
        # Calculate OMNI scores for all data points
        omni_scores = []
        for i in range(len(historical_data)):
            score = self.calculate_omni_score(historical_data.iloc[i])
            omni_scores.append(score)
        
        omni_scores = np.array(omni_scores)
        
        # Generate trading signals (simple threshold strategy)
        buy_threshold = 0.6
        sell_threshold = 0.4
        
        positions = np.where(omni_scores > buy_threshold, 1.0,
                           np.where(omni_scores < sell_threshold, -1.0, 0.0))
        
        # Calculate returns using 'close' column for live data
        price_returns = historical_data['close'].pct_change().fillna(0)
        strategy_returns = positions[:-1] * price_returns[1:]
        
        # Calculate performance metrics
        cumulative_returns = (1 + strategy_returns).cumprod()
        total_return = (cumulative_returns.iloc[-1] - 1) * 100
        
        # Sharpe ratio
        sharpe_ratio = np.sqrt(252) * strategy_returns.mean() / strategy_returns.std() if strategy_returns.std() > 0 else 0
        
        # Maximum drawdown
        rolling_max = cumulative_returns.expanding().max()
        drawdowns = (cumulative_returns - rolling_max) / rolling_max
        max_drawdown = drawdowns.min() * 100
        
        # Win rate
        winning_trades = (strategy_returns > 0).sum()
        total_trades = (strategy_returns != 0).sum()
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        # Generate dates
        dates = [datetime.now() - timedelta(days=i) for i in range(len(historical_data))][::-1]
        
        # Benchmark (buy and hold)
        benchmark_returns = (historical_data['close'] / historical_data['close'].iloc[0] - 1) * 100
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'equity_curve': (cumulative_returns - 1) * 100,
            'benchmark': benchmark_returns,
            'dates': dates,
            'trade_returns': strategy_returns * 100,
            'rolling_sharpe': self._calculate_rolling_sharpe(strategy_returns),
            'rolling_volatility': self._calculate_rolling_volatility(strategy_returns)
        }
    
    def _calculate_rolling_sharpe(self, returns, window=30):
        """Calculate rolling Sharpe ratio"""
        rolling_mean = returns.rolling(window=window).mean()
        rolling_std = returns.rolling(window=window).std()
        rolling_sharpe = np.sqrt(252) * rolling_mean / rolling_std
        return rolling_sharpe.fillna(0)
    
    def _calculate_rolling_volatility(self, returns, window=30):
        """Calculate rolling volatility"""
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252) * 100
        return rolling_vol.fillna(0)
