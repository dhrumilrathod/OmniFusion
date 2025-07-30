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
        Extract features for each of the 9 intelligence domains
        
        Args:
            data: Dictionary or Series containing market data
            
        Returns:
            Dictionary with features for each domain
        """
        features = {}
        
        # Domain 1: Price Action
        features['domain_1'] = np.array([
            data.get('price', 100.0),
            data.get('high', 102.0) - data.get('low', 98.0),  # Range
            data.get('close', 100.0) - data.get('open', 99.0),  # Price change
            data.get('rsi', 50.0),
            data.get('macd', 0.0)
        ])
        
        # Domain 2: Volume
        features['domain_2'] = np.array([
            data.get('volume', 1000000),
            data.get('vwap', 100.0),
            data.get('volume_sma', 1000000),
            data.get('obv', 0.0)
        ])
        
        # Domain 3: Fundamentals
        features['domain_3'] = np.array([
            data.get('pe_ratio', 15.0),
            data.get('market_cap', 1e9),
            data.get('dividend_yield', 0.02),
            data.get('book_value', 50.0)
        ])
        
        # Domain 4: Quantitative
        features['domain_4'] = np.array([
            data.get('volatility', 0.2),
            data.get('beta', 1.0),
            data.get('correlation', 0.5),
            data.get('skewness', 0.0),
            data.get('kurtosis', 3.0)
        ])
        
        # Domain 5: Order Flow
        features['domain_5'] = np.array([
            data.get('bid_ask_spread', 0.01),
            data.get('order_imbalance', 0.0),
            data.get('large_trades', 100),
            data.get('tick_direction', 0.0)
        ])
        
        # Domain 6: Sentiment
        features['domain_6'] = np.array([
            data.get('sentiment_score', 0.5),
            data.get('news_sentiment', 0.0),
            data.get('social_mentions', 1000),
            data.get('analyst_rating', 3.0)
        ])
        
        # Domain 7: Liquidity
        features['domain_7'] = np.array([
            data.get('liquidity_ratio', 1.0),
            data.get('depth', 10000),
            data.get('turnover', 0.1),
            data.get('impact_cost', 0.001)
        ])
        
        # Domain 8: ML Predictions
        features['domain_8'] = np.array([
            data.get('ml_prediction_1', 0.5),
            data.get('ml_prediction_2', 0.5),
            data.get('ml_confidence', 0.8),
            data.get('ensemble_score', 0.6)
        ])
        
        # Domain 9: Behavioral
        features['domain_9'] = np.array([
            data.get('fear_greed_index', 50.0),
            data.get('volatility_smile', 0.0),
            data.get('put_call_ratio', 1.0),
            data.get('insider_trading', 0.0)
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
        
        # Apply sigmoid activation
        omni_score = expit(total_sum)
        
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
