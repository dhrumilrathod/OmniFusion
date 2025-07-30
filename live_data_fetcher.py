"""
Live Market Data Fetcher
Fetches real-time market data from various sources
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, List, Optional, Union
import logging
from datetime import datetime, timedelta
import requests
import json
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class MarketData:
    """Container for market data"""
    symbol: str
    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: int
    bid: Optional[float] = None
    ask: Optional[float] = None
    bid_size: Optional[int] = None
    ask_size: Optional[int] = None
    
    def to_dict(self) -> Dict:
        return {
            'symbol': self.symbol,
            'timestamp': self.timestamp.isoformat(),
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume,
            'bid': self.bid,
            'ask': self.ask,
            'bid_size': self.bid_size,
            'ask_size': self.ask_size
        }


class LiveDataFetcher:
    """
    Fetches live market data from multiple sources
    Primary: Yahoo Finance (yfinance)
    Secondary: Alpha Vantage (if API key provided)
    """
    
    def __init__(self, alpha_vantage_key: Optional[str] = None):
        self.alpha_vantage_key = alpha_vantage_key
        self.cache = {}
        self.cache_duration = 60  # seconds
        
        logger.info("Live Data Fetcher initialized")
    
    def fetch_ticker_data(self, symbol: str, period: str = "1mo", interval: str = "1d") -> pd.DataFrame:
        """
        Fetch historical and current data for a ticker
        
        Args:
            symbol: Ticker symbol (e.g., 'AAPL')
            period: Data period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
            
        Returns:
            DataFrame with OHLCV data and calculated indicators
        """
        try:
            # Check cache first
            cache_key = f"{symbol}_{period}_{interval}"
            if cache_key in self.cache:
                cached_time, cached_data = self.cache[cache_key]
                if time.time() - cached_time < self.cache_duration:
                    return cached_data
            
            # Fetch from yfinance
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                logger.warning(f"No data received for {symbol}")
                return self._generate_fallback_data(symbol)
            
            # Clean column names
            df.columns = [col.lower() for col in df.columns]
            
            # Add technical indicators
            df = self._add_technical_indicators(df)
            
            # Add market microstructure estimates
            df = self._estimate_microstructure(df)
            
            # Cache the result
            self.cache[cache_key] = (time.time(), df)
            
            logger.info(f"Fetched {len(df)} rows for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            return self._generate_fallback_data(symbol)
    
    def fetch_live_quote(self, symbol: str) -> Optional[MarketData]:
        """
        Fetch live quote data for a ticker
        
        Returns:
            MarketData object with current quote
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Try to get real-time data
            if 'bid' in info and 'ask' in info:
                return MarketData(
                    symbol=symbol,
                    timestamp=pd.Timestamp.now(),
                    open=info.get('open', info.get('regularMarketOpen', 0)),
                    high=info.get('dayHigh', info.get('regularMarketDayHigh', 0)),
                    low=info.get('dayLow', info.get('regularMarketDayLow', 0)),
                    close=info.get('regularMarketPrice', info.get('currentPrice', 0)),
                    volume=info.get('volume', info.get('regularMarketVolume', 0)),
                    bid=info.get('bid', None),
                    ask=info.get('ask', None),
                    bid_size=info.get('bidSize', None),
                    ask_size=info.get('askSize', None)
                )
            else:
                # Fallback to latest historical data
                df = self.fetch_ticker_data(symbol, period="1d", interval="1m")
                if not df.empty:
                    latest = df.iloc[-1]
                    return MarketData(
                        symbol=symbol,
                        timestamp=df.index[-1],
                        open=latest['open'],
                        high=latest['high'],
                        low=latest['low'],
                        close=latest['close'],
                        volume=int(latest['volume'])
                    )
            
            return None
            
        except Exception as e:
            logger.error(f"Error fetching live quote for {symbol}: {str(e)}")
            return None
    
    def fetch_market_indicators(self) -> Dict[str, float]:
        """
        Fetch market-wide indicators (VIX, market breadth, etc.)
        """
        indicators = {}
        
        try:
            # Fetch VIX
            vix_data = self.fetch_ticker_data("^VIX", period="1d", interval="1m")
            if not vix_data.empty:
                indicators['vix'] = vix_data['close'].iloc[-1]
            else:
                indicators['vix'] = 20.0  # Default VIX
            
            # Fetch S&P 500 for market context
            spy_data = self.fetch_ticker_data("SPY", period="5d", interval="1h")
            if not spy_data.empty:
                # Calculate market momentum
                returns = spy_data['close'].pct_change()
                indicators['market_momentum'] = returns.rolling(24).mean().iloc[-1]
                indicators['market_volatility'] = returns.rolling(24).std().iloc[-1] * np.sqrt(252)
            
        except Exception as e:
            logger.error(f"Error fetching market indicators: {str(e)}")
            # Default values
            indicators.setdefault('vix', 20.0)
            indicators.setdefault('market_momentum', 0.0)
            indicators.setdefault('market_volatility', 0.15)
        
        return indicators
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to the dataframe"""
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Simple Moving Averages
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        
        # Exponential Moving Average
        df['ema_12'] = df['close'].ewm(span=12, adjust=False).mean()
        df['ema_26'] = df['close'].ewm(span=26, adjust=False).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_diff'] = df['macd'] - df['macd_signal']
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (2 * bb_std)
        df['bb_lower'] = df['bb_middle'] - (2 * bb_std)
        
        # ATR (Average True Range)
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['atr'] = true_range.rolling(14).mean()
        
        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # OBV (On Balance Volume)
        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        
        # VWAP (Volume Weighted Average Price)
        df['vwap'] = (df['volume'] * (df['high'] + df['low'] + df['close']) / 3).cumsum() / df['volume'].cumsum()
        
        return df
    
    def _estimate_microstructure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Estimate market microstructure variables"""
        df = df.copy()
        
        # Estimate bid-ask spread from high-low
        df['spread_estimate'] = (df['high'] - df['low']) / df['close']
        
        # Liquidity proxy (inverse of Amihud illiquidity)
        returns = df['close'].pct_change()
        df['liquidity_proxy'] = df['volume'] / (np.abs(returns) + 1e-10)
        df['liquidity_score'] = df['liquidity_proxy'].rolling(20).rank(pct=True)
        
        # Volatility measures
        df['realized_volatility'] = returns.rolling(20).std() * np.sqrt(252)
        df['volatility_percentile'] = df['realized_volatility'].rolling(100).rank(pct=True)
        
        return df
    
    def _generate_fallback_data(self, symbol: str) -> pd.DataFrame:
        """
        Generate minimal fallback data structure
        This should only be used for system testing when no live data is available
        """
        logger.warning(f"Using fallback data structure for {symbol}")
        
        # Create empty dataframe with required columns
        dates = pd.date_range(end=pd.Timestamp.now(), periods=100, freq='1h')
        
        df = pd.DataFrame(index=dates)
        df['open'] = 100.0
        df['high'] = 100.0
        df['low'] = 100.0
        df['close'] = 100.0
        df['volume'] = 1000000
        
        # Add basic indicators with default values
        df['rsi'] = 50.0
        df['macd'] = 0.0
        df['atr'] = 1.0
        df['spread_estimate'] = 0.001
        df['liquidity_score'] = 0.5
        df['realized_volatility'] = 0.15
        
        return df
    
    def stream_data(self, symbol: str, callback, interval: int = 5):
        """
        Stream live data at regular intervals
        
        Args:
            symbol: Ticker symbol
            callback: Function to call with new data
            interval: Update interval in seconds
        """
        logger.info(f"Starting data stream for {symbol} with {interval}s interval")
        
        while True:
            try:
                # Fetch latest data
                quote = self.fetch_live_quote(symbol)
                if quote:
                    callback(quote)
                
                time.sleep(interval)
                
            except KeyboardInterrupt:
                logger.info("Data stream stopped")
                break
            except Exception as e:
                logger.error(f"Error in data stream: {str(e)}")
                time.sleep(interval)


def create_market_data_generator(fetcher: LiveDataFetcher, symbol: str) -> callable:
    """
    Create a data generator function that returns current market data
    
    Returns:
        Function that returns DataFrame with current market data
    """
    def get_market_data():
        try:
            # Get recent historical data
            df = fetcher.fetch_ticker_data(symbol, period="1mo", interval="1h")
            
            # Get latest quote
            quote = fetcher.fetch_live_quote(symbol)
            
            if quote and not df.empty:
                # Update the last row with live data if available
                df.loc[df.index[-1], 'close'] = quote.close
                df.loc[df.index[-1], 'volume'] = quote.volume
                
                # Add current spread if available
                if quote.bid and quote.ask:
                    df.loc[df.index[-1], 'spread_estimate'] = (quote.ask - quote.bid) / quote.close
            
            return df
            
        except Exception as e:
            logger.error(f"Error generating market data: {str(e)}")
            return None
    
    return get_market_data