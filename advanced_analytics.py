"""
Advanced Analytics Engine for OMNI Indicator System
Provides sophisticated market analysis capabilities
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime, timedelta
from scipy import stats
from scipy.signal import find_peaks
from scipy.optimize import minimize_scalar

logger = logging.getLogger(__name__)

class AdvancedAnalytics:
    """Advanced analytics for market intelligence"""
    
    def __init__(self):
        self.analysis_cache = {}
        self.pattern_cache = {}
        
    def calculate_market_intelligence(self, market_data: pd.DataFrame) -> Dict:
        """Calculate comprehensive market intelligence metrics"""
        
        if market_data.empty:
            return self._empty_intelligence()
        
        try:
            # Price analysis
            price_metrics = self._analyze_price_dynamics(market_data)
            
            # Volume analysis
            volume_metrics = self._analyze_volume_patterns(market_data)
            
            # Volatility analysis
            volatility_metrics = self._analyze_volatility_regime(market_data)
            
            # Momentum analysis
            momentum_metrics = self._analyze_momentum_signals(market_data)
            
            # Support/Resistance analysis
            sr_metrics = self._analyze_support_resistance(market_data)
            
            # Market microstructure
            microstructure_metrics = self._analyze_microstructure(market_data)
            
            # Risk assessment
            risk_metrics = self._calculate_risk_metrics(market_data)
            
            # Regime detection
            regime_metrics = self._detect_market_regime(market_data)
            
            return {
                'price_dynamics': price_metrics,
                'volume_patterns': volume_metrics,
                'volatility_regime': volatility_metrics,
                'momentum_signals': momentum_metrics,
                'support_resistance': sr_metrics,
                'microstructure': microstructure_metrics,
                'risk_assessment': risk_metrics,
                'market_regime': regime_metrics,
                'timestamp': datetime.now(),
                'confidence_score': self._calculate_confidence_score(market_data)
            }
            
        except Exception as e:
            logger.error(f"Error in market intelligence calculation: {e}")
            return self._empty_intelligence()
    
    def _analyze_price_dynamics(self, data: pd.DataFrame) -> Dict:
        """Analyze price movement dynamics"""
        
        closes = data['close'].values
        highs = data['high'].values
        lows = data['low'].values
        
        # Price momentum
        short_ma = pd.Series(closes).rolling(5).mean().iloc[-1]
        long_ma = pd.Series(closes).rolling(20).mean().iloc[-1]
        momentum_strength = (short_ma / long_ma - 1) * 100 if long_ma > 0 else 0
        
        # Price acceleration
        returns = np.diff(closes) / closes[:-1]
        acceleration = np.diff(returns[-10:]).mean() if len(returns) > 10 else 0
        
        # Trend strength
        trend_slope = stats.linregress(range(len(closes[-20:])), closes[-20:])[0] if len(closes) >= 20 else 0
        trend_r2 = stats.linregress(range(len(closes[-20:])), closes[-20:])[2]**2 if len(closes) >= 20 else 0
        
        # Price efficiency
        close_to_close = abs(closes[-1] - closes[-20]) if len(closes) >= 20 else 0
        path_length = np.sum(np.abs(np.diff(closes[-20:]))) if len(closes) >= 20 else 1
        efficiency = close_to_close / path_length if path_length > 0 else 0
        
        return {
            'momentum_strength': momentum_strength,
            'acceleration': acceleration * 10000,  # Scale for display
            'trend_slope': trend_slope,
            'trend_strength': trend_r2,
            'price_efficiency': efficiency,
            'current_price': closes[-1],
            'price_change_pct': (closes[-1] / closes[-2] - 1) * 100 if len(closes) > 1 else 0
        }
    
    def _analyze_volume_patterns(self, data: pd.DataFrame) -> Dict:
        """Analyze volume patterns and anomalies"""
        
        volumes = data['volume'].values
        closes = data['close'].values
        
        # Volume momentum
        vol_ma_short = pd.Series(volumes).rolling(5).mean().iloc[-1]
        vol_ma_long = pd.Series(volumes).rolling(20).mean().iloc[-1]
        volume_momentum = (vol_ma_short / vol_ma_long - 1) * 100 if vol_ma_long > 0 else 0
        
        # Volume-Price correlation
        price_changes = np.diff(closes[-20:]) if len(closes) >= 20 else np.array([0])
        volume_changes = np.diff(volumes[-20:]) if len(volumes) >= 20 else np.array([0])
        
        vp_correlation = np.corrcoef(price_changes, volume_changes)[0, 1] if len(price_changes) > 1 else 0
        vp_correlation = 0 if np.isnan(vp_correlation) else vp_correlation
        
        # Volume spikes
        vol_threshold = np.percentile(volumes[-50:], 90) if len(volumes) >= 50 else volumes.mean()
        current_vol_percentile = stats.percentileofscore(volumes[-50:], volumes[-1]) if len(volumes) >= 50 else 50
        
        # On-Balance Volume trend
        price_direction = np.sign(np.diff(closes))
        obv_changes = volumes[1:] * price_direction
        obv_trend = np.sum(obv_changes[-10:]) if len(obv_changes) >= 10 else 0
        
        return {
            'volume_momentum': volume_momentum,
            'volume_price_correlation': vp_correlation,
            'volume_percentile': current_vol_percentile,
            'volume_anomaly': volumes[-1] > vol_threshold,
            'obv_trend_strength': obv_trend / volumes.mean() if volumes.mean() > 0 else 0,
            'current_volume': volumes[-1],
            'average_volume': volumes.mean()
        }
    
    def _analyze_volatility_regime(self, data: pd.DataFrame) -> Dict:
        """Detect and analyze volatility regimes"""
        
        closes = data['close'].values
        returns = np.diff(closes) / closes[:-1]
        
        # Realized volatility (different lookback periods)
        vol_5d = np.std(returns[-5:]) * np.sqrt(252) if len(returns) >= 5 else 0
        vol_20d = np.std(returns[-20:]) * np.sqrt(252) if len(returns) >= 20 else 0
        vol_60d = np.std(returns[-60:]) * np.sqrt(252) if len(returns) >= 60 else 0
        
        # Volatility of volatility
        rolling_vol = pd.Series(returns).rolling(10).std()
        vol_of_vol = rolling_vol.std() if len(rolling_vol.dropna()) > 0 else 0
        
        # GARCH-like volatility clustering
        abs_returns = np.abs(returns)
        vol_clustering = np.corrcoef(abs_returns[:-1], abs_returns[1:])[0, 1] if len(abs_returns) > 1 else 0
        vol_clustering = 0 if np.isnan(vol_clustering) else vol_clustering
        
        # Volatility regime classification
        vol_percentile = stats.percentileofscore(pd.Series(returns).rolling(20).std().dropna(), vol_20d)
        
        regime = "low" if vol_percentile < 33 else "high" if vol_percentile > 67 else "normal"
        
        return {
            'current_volatility': vol_20d,
            'short_term_vol': vol_5d,
            'long_term_vol': vol_60d,
            'volatility_of_volatility': vol_of_vol,
            'volatility_clustering': vol_clustering,
            'volatility_regime': regime,
            'volatility_percentile': vol_percentile,
            'vol_mean_reversion': abs(vol_5d - vol_20d) / vol_20d if vol_20d > 0 else 0
        }
    
    def _analyze_momentum_signals(self, data: pd.DataFrame) -> Dict:
        """Analyze momentum across multiple timeframes"""
        
        closes = data['close'].values
        
        # Multi-timeframe momentum
        mom_1d = (closes[-1] / closes[-2] - 1) * 100 if len(closes) > 1 else 0
        mom_5d = (closes[-1] / closes[-6] - 1) * 100 if len(closes) > 5 else 0
        mom_20d = (closes[-1] / closes[-21] - 1) * 100 if len(closes) > 20 else 0
        
        # Rate of Change momentum
        roc_short = mom_5d
        roc_long = mom_20d
        momentum_divergence = roc_short - roc_long
        
        # Momentum acceleration
        mom_series = pd.Series(closes).pct_change().rolling(5).mean()
        momentum_acceleration = mom_series.diff().iloc[-1] * 10000 if len(mom_series.dropna()) > 1 else 0
        
        # RSI-like momentum
        gains = pd.Series(np.diff(closes)).apply(lambda x: x if x > 0 else 0)
        losses = pd.Series(np.diff(closes)).apply(lambda x: -x if x < 0 else 0)
        
        avg_gain = gains.rolling(14).mean().iloc[-1] if len(gains) >= 14 else 0
        avg_loss = losses.rolling(14).mean().iloc[-1] if len(losses) >= 14 else 0
        
        rs = avg_gain / avg_loss if avg_loss > 0 else 100
        rsi = 100 - (100 / (1 + rs))
        
        return {
            'momentum_1d': mom_1d,
            'momentum_5d': mom_5d,
            'momentum_20d': mom_20d,
            'momentum_divergence': momentum_divergence,
            'momentum_acceleration': momentum_acceleration,
            'rsi': rsi,
            'momentum_strength': abs(momentum_divergence),
            'momentum_direction': np.sign(momentum_divergence)
        }
    
    def _analyze_support_resistance(self, data: pd.DataFrame) -> Dict:
        """Identify support and resistance levels"""
        
        highs = data['high'].values
        lows = data['low'].values
        closes = data['close'].values
        
        # Find peaks and troughs
        resistance_peaks, _ = find_peaks(highs, distance=5, prominence=np.std(highs)*0.5)
        support_troughs, _ = find_peaks(-lows, distance=5, prominence=np.std(lows)*0.5)
        
        current_price = closes[-1]
        
        # Nearest resistance
        if len(resistance_peaks) > 0:
            resistance_levels = highs[resistance_peaks]
            above_current = resistance_levels[resistance_levels > current_price]
            nearest_resistance = np.min(above_current) if len(above_current) > 0 else np.max(resistance_levels)
        else:
            nearest_resistance = np.max(highs)
        
        # Nearest support
        if len(support_troughs) > 0:
            support_levels = lows[support_troughs]
            below_current = support_levels[support_levels < current_price]
            nearest_support = np.max(below_current) if len(below_current) > 0 else np.min(support_levels)
        else:
            nearest_support = np.min(lows)
        
        # Support/Resistance strength
        resistance_distance = (nearest_resistance - current_price) / current_price * 100
        support_distance = (current_price - nearest_support) / current_price * 100
        
        return {
            'nearest_resistance': nearest_resistance,
            'nearest_support': nearest_support,
            'resistance_distance': resistance_distance,
            'support_distance': support_distance,
            'sr_ratio': resistance_distance / support_distance if support_distance > 0 else 1,
            'price_position': (current_price - nearest_support) / (nearest_resistance - nearest_support) if nearest_resistance != nearest_support else 0.5
        }
    
    def _analyze_microstructure(self, data: pd.DataFrame) -> Dict:
        """Analyze market microstructure indicators"""
        
        opens = data['open'].values
        highs = data['high'].values
        lows = data['low'].values
        closes = data['close'].values
        
        # Intraday patterns
        opening_gaps = (opens[1:] - closes[:-1]) / closes[:-1] if len(closes) > 1 else np.array([0])
        gap_tendency = np.mean(opening_gaps[-10:]) if len(opening_gaps) >= 10 else 0
        
        # High-Low range analysis
        true_ranges = np.maximum(highs - lows, np.maximum(np.abs(highs - np.roll(closes, 1)), np.abs(lows - np.roll(closes, 1))))
        atr = np.mean(true_ranges[-14:]) if len(true_ranges) >= 14 else np.mean(true_ranges)
        
        # Close position within range
        if len(data) > 0:
            close_position = (closes[-1] - lows[-1]) / (highs[-1] - lows[-1]) if highs[-1] != lows[-1] else 0.5
        else:
            close_position = 0.5
        
        # Price pressure
        buying_pressure = (closes - lows) / (highs - lows)
        buying_pressure = buying_pressure[~np.isnan(buying_pressure)]
        avg_buying_pressure = np.mean(buying_pressure[-10:]) if len(buying_pressure) >= 10 else 0.5
        
        return {
            'opening_gap_tendency': gap_tendency * 100,
            'average_true_range': atr,
            'close_position_in_range': close_position,
            'buying_pressure': avg_buying_pressure,
            'price_efficiency': close_position,
            'microstructure_quality': 1 - abs(close_position - 0.5) * 2  # Higher when close is mid-range
        }
    
    def _calculate_risk_metrics(self, data: pd.DataFrame) -> Dict:
        """Calculate comprehensive risk metrics"""
        
        closes = data['close'].values
        returns = np.diff(closes) / closes[:-1] if len(closes) > 1 else np.array([0])
        
        # Value at Risk (95% confidence)
        var_95 = np.percentile(returns, 5) * 100 if len(returns) > 0 else 0
        
        # Conditional Value at Risk
        cvar_95 = np.mean(returns[returns <= np.percentile(returns, 5)]) * 100 if len(returns) > 0 else 0
        
        # Maximum Drawdown
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = np.min(drawdown) * 100 if len(drawdown) > 0 else 0
        
        # Sharpe-like ratio
        excess_returns = returns - 0.02/252  # Assuming 2% risk-free rate
        sharpe_ratio = np.mean(excess_returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        
        # Downside deviation
        negative_returns = returns[returns < 0]
        downside_deviation = np.std(negative_returns) * np.sqrt(252) if len(negative_returns) > 0 else 0
        
        return {
            'var_95': var_95,
            'cvar_95': cvar_95,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'downside_deviation': downside_deviation,
            'return_volatility_ratio': np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0,
            'risk_score': min(100, max(0, 50 + var_95 * 5))  # 0-100 scale, lower is riskier
        }
    
    def _detect_market_regime(self, data: pd.DataFrame) -> Dict:
        """Detect current market regime"""
        
        closes = data['close'].values
        volumes = data['volume'].values
        
        if len(closes) < 20:
            return {'regime': 'insufficient_data', 'confidence': 0}
        
        # Price trend
        short_ma = np.mean(closes[-5:])
        long_ma = np.mean(closes[-20:])
        trend_direction = "bullish" if short_ma > long_ma else "bearish"
        trend_strength = abs(short_ma / long_ma - 1)
        
        # Volatility regime
        returns = np.diff(closes) / closes[:-1]
        current_vol = np.std(returns[-20:])
        historical_vol = np.std(returns)
        vol_regime = "high_vol" if current_vol > historical_vol * 1.2 else "low_vol" if current_vol < historical_vol * 0.8 else "normal_vol"
        
        # Volume regime
        current_vol_avg = np.mean(volumes[-5:])
        historical_vol_avg = np.mean(volumes)
        volume_regime = "high_volume" if current_vol_avg > historical_vol_avg * 1.2 else "low_volume" if current_vol_avg < historical_vol_avg * 0.8 else "normal_volume"
        
        # Overall regime
        regime_score = 0
        if trend_direction == "bullish":
            regime_score += 1
        if vol_regime == "low_vol":
            regime_score += 1
        if volume_regime == "high_volume":
            regime_score += 1
        
        if regime_score >= 2:
            overall_regime = "favorable"
        elif regime_score <= 1:
            overall_regime = "unfavorable"
        else:
            overall_regime = "neutral"
        
        confidence = trend_strength * 100
        
        return {
            'regime': overall_regime,
            'trend_direction': trend_direction,
            'volatility_regime': vol_regime,
            'volume_regime': volume_regime,
            'confidence': min(100, confidence),
            'trend_strength': trend_strength
        }
    
    def _calculate_confidence_score(self, data: pd.DataFrame) -> float:
        """Calculate overall confidence in analysis"""
        
        data_quality = min(100, len(data) / 100 * 100)  # More data = higher confidence
        
        closes = data['close'].values
        if len(closes) < 2:
            return 0
        
        # Price consistency (less noise = higher confidence)
        returns = np.diff(closes) / closes[:-1]
        noise_level = np.std(returns) / np.abs(np.mean(returns)) if np.mean(returns) != 0 else 1
        consistency_score = max(0, 100 - noise_level * 50)
        
        # Volume consistency
        volumes = data['volume'].values
        volume_cv = np.std(volumes) / np.mean(volumes) if np.mean(volumes) > 0 else 1
        volume_consistency = max(0, 100 - volume_cv * 100)
        
        # Overall confidence
        confidence = (data_quality * 0.4 + consistency_score * 0.4 + volume_consistency * 0.2)
        return min(100, max(0, confidence))
    
    def _empty_intelligence(self) -> Dict:
        """Return empty intelligence structure"""
        return {
            'price_dynamics': {},
            'volume_patterns': {},
            'volatility_regime': {},
            'momentum_signals': {},
            'support_resistance': {},
            'microstructure': {},
            'risk_assessment': {},
            'market_regime': {'regime': 'unknown', 'confidence': 0},
            'timestamp': datetime.now(),
            'confidence_score': 0
        }