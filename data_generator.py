import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class DataGenerator:
    """
    Generate realistic financial market data for the OMNI system
    """
    
    def __init__(self, seed=42):
        np.random.seed(seed)
        random.seed(seed)
        self.base_price = 100.0
        self.current_time = datetime.now()
        
    def generate_historical_data(self, n_points=1000):
        """
        Generate historical market data
        
        Args:
            n_points: Number of data points to generate
            
        Returns:
            DataFrame with historical data
        """
        dates = [self.current_time - timedelta(minutes=i) for i in range(n_points)][::-1]
        
        # Price simulation with realistic patterns
        prices = self._simulate_price_series(n_points)
        
        # Volume simulation
        volumes = self._simulate_volume_series(n_points, prices)
        
        # Technical indicators
        data = {
            'timestamp': dates,
            'price': prices,
            'open': prices * (1 + np.random.normal(0, 0.001, n_points)),
            'high': prices * (1 + np.abs(np.random.normal(0, 0.005, n_points))),
            'low': prices * (1 - np.abs(np.random.normal(0, 0.005, n_points))),
            'close': prices,
            'volume': volumes,
            'vwap': self._calculate_vwap(prices, volumes),
            'rsi': self._calculate_rsi(prices),
            'macd': self._calculate_macd(prices),
            'obv': self._calculate_obv(prices, volumes),
            'volatility': self._calculate_rolling_volatility(prices),
            'volume_sma': self._calculate_sma(volumes, 20),
        }
        
        # Add fundamental data
        data.update(self._generate_fundamental_data(n_points))
        
        # Add quantitative metrics
        data.update(self._generate_quant_data(n_points, prices))
        
        # Add order flow data
        data.update(self._generate_order_flow_data(n_points))
        
        # Add sentiment data
        data.update(self._generate_sentiment_data(n_points))
        
        # Add liquidity data
        data.update(self._generate_liquidity_data(n_points, volumes))
        
        # Add ML predictions
        data.update(self._generate_ml_predictions(n_points, prices))
        
        # Add behavioral data
        data.update(self._generate_behavioral_data(n_points))
        
        return pd.DataFrame(data)
    
    def generate_current_data(self):
        """Generate current real-time data point"""
        # Update current price with random walk
        self.base_price *= (1 + np.random.normal(0, 0.001))
        
        current_volume = np.random.lognormal(13, 0.5)  # Log-normal volume
        
        data = {
            'timestamp': datetime.now(),
            'price': self.base_price,
            'open': self.base_price * (1 + np.random.normal(0, 0.001)),
            'high': self.base_price * (1 + abs(np.random.normal(0, 0.005))),
            'low': self.base_price * (1 - abs(np.random.normal(0, 0.005))),
            'close': self.base_price,
            'volume': current_volume,
            'vwap': self.base_price * (1 + np.random.normal(0, 0.002)),
            'rsi': 50 + 30 * np.random.normal(0, 1),
            'macd': np.random.normal(0, 0.5),
            'obv': np.random.normal(0, 1000000),
            'volatility': abs(np.random.normal(0.2, 0.05)),
            'volume_sma': current_volume * (1 + np.random.normal(0, 0.1)),
            
            # Fundamental data
            'pe_ratio': 15 + np.random.normal(0, 3),
            'market_cap': 1e9 * (1 + np.random.normal(0, 0.05)),
            'dividend_yield': 0.02 + np.random.normal(0, 0.005),
            'book_value': 50 + np.random.normal(0, 10),
            
            # Quantitative data
            'beta': 1.0 + np.random.normal(0, 0.2),
            'correlation': np.random.uniform(-1, 1),
            'skewness': np.random.normal(0, 1),
            'kurtosis': 3 + abs(np.random.normal(0, 2)),
            
            # Order flow data
            'bid_ask_spread': abs(np.random.normal(0.01, 0.005)),
            'order_imbalance': np.random.normal(0, 0.5),
            'large_trades': np.random.poisson(100),
            'tick_direction': np.random.choice([-1, 0, 1]),
            
            # Sentiment data
            'sentiment_score': np.random.uniform(0, 1),
            'news_sentiment': np.random.normal(0, 1),
            'social_mentions': np.random.poisson(1000),
            'analyst_rating': np.random.uniform(1, 5),
            
            # Liquidity data
            'liquidity_ratio': abs(np.random.normal(1, 0.3)),
            'depth': np.random.lognormal(9, 0.5),
            'turnover': abs(np.random.normal(0.1, 0.05)),
            'impact_cost': abs(np.random.normal(0.001, 0.0005)),
            
            # ML predictions
            'ml_prediction_1': np.random.uniform(0, 1),
            'ml_prediction_2': np.random.uniform(0, 1),
            'ml_confidence': np.random.uniform(0.5, 1.0),
            'ensemble_score': np.random.uniform(0, 1),
            
            # Behavioral data
            'fear_greed_index': np.random.uniform(0, 100),
            'volatility_smile': np.random.normal(0, 0.1),
            'put_call_ratio': abs(np.random.normal(1, 0.3)),
            'insider_trading': np.random.normal(0, 1)
        }
        
        return data
    
    def _simulate_price_series(self, n_points):
        """Simulate realistic price series with trends and volatility clustering"""
        prices = [self.base_price]
        volatility = 0.02
        
        for i in range(1, n_points):
            # Volatility clustering
            volatility = 0.98 * volatility + 0.02 * abs(np.random.normal(0, 0.01))
            
            # Price change with drift
            drift = 0.0001  # Small positive drift
            shock = np.random.normal(drift, volatility)
            
            # Add some mean reversion
            mean_reversion = -0.001 * (prices[-1] - self.base_price) / self.base_price
            
            new_price = prices[-1] * (1 + shock + mean_reversion)
            prices.append(max(new_price, 1.0))  # Ensure positive prices
        
        return np.array(prices)
    
    def _simulate_volume_series(self, n_points, prices):
        """Simulate volume series correlated with price movements"""
        volumes = []
        base_volume = 1000000
        
        for i in range(n_points):
            if i == 0:
                volume = base_volume
            else:
                # Volume increases with price volatility
                price_change = abs((prices[i] - prices[i-1]) / prices[i-1])
                volume_multiplier = 1 + 5 * price_change
                
                # Add random component
                volume = base_volume * volume_multiplier * np.random.lognormal(0, 0.3)
                
            volumes.append(volume)
        
        return np.array(volumes)
    
    def _calculate_vwap(self, prices, volumes):
        """Calculate Volume-Weighted Average Price"""
        return prices  # Simplified - in reality would be cumulative
    
    def _calculate_rsi(self, prices, period=14):
        """Calculate Relative Strength Index"""
        changes = np.diff(prices)
        gains = np.where(changes > 0, changes, 0)
        losses = np.where(changes < 0, -changes, 0)
        
        rsi_values = []
        for i in range(len(prices)):
            if i < period:
                rsi_values.append(50)  # Neutral RSI
            else:
                avg_gain = np.mean(gains[max(0, i-period):i])
                avg_loss = np.mean(losses[max(0, i-period):i])
                
                if avg_loss == 0:
                    rsi = 100
                else:
                    rs = avg_gain / avg_loss
                    rsi = 100 - (100 / (1 + rs))
                
                rsi_values.append(rsi)
        
        return np.array(rsi_values)
    
    def _calculate_macd(self, prices):
        """Calculate MACD"""
        ema_12 = self._calculate_ema(prices, 12)
        ema_26 = self._calculate_ema(prices, 26)
        return ema_12 - ema_26
    
    def _calculate_ema(self, prices, period):
        """Calculate Exponential Moving Average"""
        alpha = 2 / (period + 1)
        ema = [prices[0]]
        
        for i in range(1, len(prices)):
            ema.append(alpha * prices[i] + (1 - alpha) * ema[-1])
        
        return np.array(ema)
    
    def _calculate_obv(self, prices, volumes):
        """Calculate On-Balance Volume"""
        obv = [0]
        
        for i in range(1, len(prices)):
            if prices[i] > prices[i-1]:
                obv.append(obv[-1] + volumes[i])
            elif prices[i] < prices[i-1]:
                obv.append(obv[-1] - volumes[i])
            else:
                obv.append(obv[-1])
        
        return np.array(obv)
    
    def _calculate_rolling_volatility(self, prices, window=20):
        """Calculate rolling volatility"""
        returns = np.diff(np.log(prices))
        volatility = []
        
        for i in range(len(prices)):
            if i < window:
                volatility.append(0.2)  # Default volatility
            else:
                vol = np.std(returns[max(0, i-window):i]) * np.sqrt(252)
                volatility.append(vol)
        
        return np.array(volatility)
    
    def _calculate_sma(self, series, window):
        """Calculate Simple Moving Average"""
        sma = []
        for i in range(len(series)):
            if i < window:
                sma.append(series[i])
            else:
                sma.append(np.mean(series[max(0, i-window):i]))
        
        return np.array(sma)
    
    def _generate_fundamental_data(self, n_points):
        """Generate fundamental analysis data"""
        return {
            'pe_ratio': 15 + np.random.normal(0, 3, n_points),
            'market_cap': 1e9 * (1 + np.random.normal(0, 0.05, n_points)),
            'dividend_yield': 0.02 + np.random.normal(0, 0.005, n_points),
            'book_value': 50 + np.random.normal(0, 10, n_points)
        }
    
    def _generate_quant_data(self, n_points, prices):
        """Generate quantitative metrics"""
        return {
            'beta': 1.0 + np.random.normal(0, 0.2, n_points),
            'correlation': np.random.uniform(-1, 1, n_points),
            'skewness': np.random.normal(0, 1, n_points),
            'kurtosis': 3 + np.abs(np.random.normal(0, 2, n_points))
        }
    
    def _generate_order_flow_data(self, n_points):
        """Generate order flow data"""
        return {
            'bid_ask_spread': np.abs(np.random.normal(0.01, 0.005, n_points)),
            'order_imbalance': np.random.normal(0, 0.5, n_points),
            'large_trades': np.random.poisson(100, n_points),
            'tick_direction': np.random.choice([-1, 0, 1], n_points)
        }
    
    def _generate_sentiment_data(self, n_points):
        """Generate sentiment analysis data"""
        return {
            'sentiment_score': np.random.uniform(0, 1, n_points),
            'news_sentiment': np.random.normal(0, 1, n_points),
            'social_mentions': np.random.poisson(1000, n_points),
            'analyst_rating': np.random.uniform(1, 5, n_points)
        }
    
    def _generate_liquidity_data(self, n_points, volumes):
        """Generate liquidity metrics"""
        return {
            'liquidity_ratio': np.abs(np.random.normal(1, 0.3, n_points)),
            'depth': np.random.lognormal(9, 0.5, n_points),
            'turnover': np.abs(np.random.normal(0.1, 0.05, n_points)),
            'impact_cost': np.abs(np.random.normal(0.001, 0.0005, n_points))
        }
    
    def _generate_ml_predictions(self, n_points, prices):
        """Generate ML prediction data"""
        return {
            'ml_prediction_1': np.random.uniform(0, 1, n_points),
            'ml_prediction_2': np.random.uniform(0, 1, n_points),
            'ml_confidence': np.random.uniform(0.5, 1.0, n_points),
            'ensemble_score': np.random.uniform(0, 1, n_points)
        }
    
    def _generate_behavioral_data(self, n_points):
        """Generate behavioral finance data"""
        return {
            'fear_greed_index': np.random.uniform(0, 100, n_points),
            'volatility_smile': np.random.normal(0, 0.1, n_points),
            'put_call_ratio': np.abs(np.random.normal(1, 0.3, n_points)),
            'insider_trading': np.random.normal(0, 1, n_points)
        }
