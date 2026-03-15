import numpy as np
import pandas as pd
from omni_engine import OMNIEngine

def debug_omni_calculation():
    """Debug OMNI score calculation"""
    
    omni_engine = OMNIEngine()
    
    # Create test data similar to verification engine
    dates = pd.date_range(start='2023-01-01', periods=50, freq='1min')
    
    # Generate realistic test data
    np.random.seed(42)
    base_price = 100.0
    returns = np.random.normal(0, 0.002, 50)
    prices = [base_price]
    
    for ret in returns[1:]:
        new_price = prices[-1] * (1 + ret)
        prices.append(new_price)
    
    prices = np.array(prices)
    
    # Create test data point
    test_data = {
        'timestamp': dates[0],
        'open': prices[0] * (1 + np.random.normal(0, 0.0003)),
        'high': prices[0] * (1 + np.abs(np.random.normal(0, 0.001))),
        'low': prices[0] * (1 - np.abs(np.random.normal(0, 0.001))),
        'close': prices[0],
        'volume': np.random.lognormal(12, 0.5),
        'vwap': prices[0] * (1 + np.random.normal(0, 0.0001)),
        'rsi': np.random.uniform(20, 80),
        'macd': np.random.normal(0, 0.05),
        'volatility': np.random.uniform(0.15, 0.35),
        'beta': np.random.uniform(0.8, 1.2),
        'correlation': np.random.uniform(-0.2, 0.2),
        'skewness': np.random.normal(0, 0.3),
        'kurtosis': np.random.uniform(2.5, 4.5),
        'pe_ratio': np.random.uniform(12, 25),
        'market_cap': np.random.lognormal(22, 1),
        'dividend_yield': np.random.uniform(0, 0.04),
        'book_value': np.random.uniform(25, 80),
        'liquidity_score': np.random.uniform(0.4, 1.0),
        'spread_estimate': np.random.uniform(0.0001, 0.005),
        'volume_sma': np.random.lognormal(12, 0.5),
        'obv': np.random.normal(0, 5e5),
        'order_imbalance': np.random.normal(0, 0.05),
        'bid_ask_spread': np.random.uniform(0.0001, 0.003),
        'market_depth': np.random.lognormal(11, 1),
        'sentiment_score': np.random.uniform(-0.8, 0.8),
        'news_sentiment': np.random.uniform(-0.7, 0.7),
        'social_sentiment': np.random.uniform(-0.6, 0.6),
        'ml_prediction': np.random.uniform(0.1, 0.9),
        'neural_confidence': np.random.uniform(0.6, 1.0),
        'behavioral_score': np.random.uniform(-0.8, 0.8),
        'momentum_score': np.random.uniform(-0.7, 0.7),
        'mean_reversion_score': np.random.uniform(-0.6, 0.6)
    }
    
    print("🔍 Debugging OMNI Score Calculation")
    print("=" * 50)
    
    # Extract features
    features = omni_engine.extract_domain_features(test_data)
    print("\n📊 Extracted Features:")
    for domain, feature_array in features.items():
        print(f"{domain}: {feature_array}")
    
    # Calculate domain weighted sums
    domain_sums = omni_engine.calculate_domain_weighted_sum(features)
    print("\n📈 Domain Weighted Sums:")
    for domain, sum_val in domain_sums.items():
        print(f"{domain}: {sum_val:.6f}")
    
    # Calculate total sum
    total_sum = sum(domain_sums.values())
    print(f"\n🔢 Total Sum: {total_sum:.6f}")
    
    # Check for NaN values
    if np.isnan(total_sum):
        print("❌ Total sum is NaN!")
        print("Checking individual domain sums:")
        for domain, sum_val in domain_sums.items():
            if np.isnan(sum_val):
                print(f"  {domain}: NaN")
    
    # Apply scaling
    scaled_sum = np.tanh(total_sum / 10.0)
    print(f"📏 Scaled Sum: {scaled_sum:.6f}")
    
    # Calculate final OMNI score
    omni_score = 1 / (1 + np.exp(-scaled_sum))
    print(f"🎯 Final OMNI Score: {omni_score:.6f}")
    
    # Check if any features contain NaN
    print("\n🔍 Checking for NaN in features:")
    for domain, feature_array in features.items():
        if np.any(np.isnan(feature_array)):
            print(f"  {domain}: Contains NaN values")
            print(f"    Values: {feature_array}")

if __name__ == "__main__":
    debug_omni_calculation() 