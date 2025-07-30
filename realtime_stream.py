"""
Real-time Price Streaming with Hyper Low Latency
Optimized for sub-second market data updates
"""

import time
import threading
import queue
import numpy as np
import pandas as pd
from typing import Dict, Callable, Optional
from datetime import datetime
import yfinance as yf
import logging

logger = logging.getLogger(__name__)


class RealTimeStream:
    """
    Hyper low-latency real-time market data streaming
    """
    
    def __init__(self, ticker: str, update_interval: float = 0.1):
        """
        Initialize real-time streamer
        
        Args:
            ticker: Stock ticker symbol
            update_interval: Update interval in seconds (default 0.1s = 100ms)
        """
        self.ticker = ticker
        self.update_interval = update_interval
        self.is_streaming = False
        self.data_queue = queue.Queue(maxsize=1000)
        self.latest_data = None
        self.stream_thread = None
        self.callbacks = []
        self.price_cache = {}
        self.last_update_time = 0
        
        # Performance metrics
        self.latency_tracker = []
        self.update_count = 0
        
        logger.info(f"RealTimeStream initialized for {ticker} with {update_interval}s interval")
    
    def add_callback(self, callback: Callable):
        """Add callback function for real-time updates"""
        self.callbacks.append(callback)
    
    def start_stream(self):
        """Start the real-time data stream"""
        if self.is_streaming:
            return
        
        self.is_streaming = True
        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()
        logger.info(f"Started real-time stream for {self.ticker}")
    
    def stop_stream(self):
        """Stop the real-time data stream"""
        self.is_streaming = False
        if self.stream_thread:
            self.stream_thread.join(timeout=1)
        logger.info(f"Stopped real-time stream for {self.ticker}")
    
    def _stream_loop(self):
        """Main streaming loop - hyper optimized for low latency"""
        ticker_obj = yf.Ticker(self.ticker)
        
        while self.is_streaming:
            try:
                start_time = time.time()
                
                # Fetch latest data with minimal overhead
                info = ticker_obj.info
                
                # Extract critical real-time data
                current_price = info.get('regularMarketPrice', info.get('currentPrice', 0))
                bid = info.get('bid', current_price)
                ask = info.get('ask', current_price)
                volume = info.get('regularMarketVolume', info.get('volume', 0))
                
                # Create lightweight data packet
                timestamp = datetime.now()
                data_packet = {
                    'timestamp': timestamp,
                    'ticker': self.ticker,
                    'price': current_price,
                    'bid': bid,
                    'ask': ask,
                    'spread': ask - bid if ask and bid else 0,
                    'volume': volume,
                    'latency_ms': (time.time() - start_time) * 1000
                }
                
                # Update latest data atomically
                self.latest_data = data_packet
                
                # Queue for processing without blocking
                try:
                    self.data_queue.put_nowait(data_packet)
                except queue.Full:
                    # Drop oldest data if queue is full
                    self.data_queue.get_nowait()
                    self.data_queue.put_nowait(data_packet)
                
                # Execute callbacks asynchronously
                for callback in self.callbacks:
                    threading.Thread(target=callback, args=(data_packet,), daemon=True).start()
                
                # Track performance
                self.update_count += 1
                self.latency_tracker.append(data_packet['latency_ms'])
                if len(self.latency_tracker) > 100:
                    self.latency_tracker.pop(0)
                
                # Precise timing for consistent updates
                elapsed = time.time() - start_time
                sleep_time = max(0, self.update_interval - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error in stream loop: {str(e)}")
                time.sleep(1)  # Brief pause on error
    
    def get_latest(self) -> Optional[Dict]:
        """Get latest data packet with zero copy"""
        return self.latest_data
    
    def get_buffered_data(self, max_items: int = 100) -> pd.DataFrame:
        """Get buffered data as DataFrame"""
        data_list = []
        
        # Drain queue without blocking
        while not self.data_queue.empty() and len(data_list) < max_items:
            try:
                data_list.append(self.data_queue.get_nowait())
            except queue.Empty:
                break
        
        if not data_list:
            return pd.DataFrame()
        
        # Convert to DataFrame efficiently
        df = pd.DataFrame(data_list)
        df.set_index('timestamp', inplace=True)
        return df
    
    def get_performance_metrics(self) -> Dict:
        """Get streaming performance metrics"""
        if not self.latency_tracker:
            return {
                'avg_latency_ms': 0,
                'min_latency_ms': 0,
                'max_latency_ms': 0,
                'updates_per_second': 0
            }
        
        return {
            'avg_latency_ms': np.mean(self.latency_tracker),
            'min_latency_ms': np.min(self.latency_tracker),
            'max_latency_ms': np.max(self.latency_tracker),
            'updates_per_second': self.update_count / max(1, time.time() - self.last_update_time)
        }


class MultiTickerStream:
    """
    Stream multiple tickers simultaneously with optimal resource usage
    """
    
    def __init__(self, update_interval: float = 0.1):
        self.update_interval = update_interval
        self.streamers = {}
        self.is_active = False
    
    def add_ticker(self, ticker: str, callback: Optional[Callable] = None):
        """Add a ticker to the multi-stream"""
        if ticker not in self.streamers:
            streamer = RealTimeStream(ticker, self.update_interval)
            if callback:
                streamer.add_callback(callback)
            self.streamers[ticker] = streamer
            
            if self.is_active:
                streamer.start_stream()
    
    def remove_ticker(self, ticker: str):
        """Remove a ticker from the multi-stream"""
        if ticker in self.streamers:
            self.streamers[ticker].stop_stream()
            del self.streamers[ticker]
    
    def start_all(self):
        """Start all ticker streams"""
        self.is_active = True
        for streamer in self.streamers.values():
            streamer.start_stream()
    
    def stop_all(self):
        """Stop all ticker streams"""
        self.is_active = False
        for streamer in self.streamers.values():
            streamer.stop_stream()
    
    def get_latest_all(self) -> Dict[str, Dict]:
        """Get latest data for all tickers"""
        return {
            ticker: streamer.get_latest()
            for ticker, streamer in self.streamers.items()
            if streamer.get_latest() is not None
        }


def create_hyper_low_latency_updater(omni_engine, quantum_kernel, execution_engine):
    """
    Create an ultra-fast update function for OMNI calculations
    """
    def update_omni_realtime(data_packet: Dict):
        """
        Update OMNI score in real-time with minimal latency
        """
        try:
            # Extract features with minimal computation
            features = {
                'feature_0': np.tanh((data_packet['price'] - data_packet.get('prev_price', data_packet['price'])) * 1000),
                'feature_1': np.tanh(data_packet['volume'] / 1e6 - 1),
                'feature_2': 0.5,  # Fundamentals placeholder
                'feature_3': np.tanh(data_packet['spread'] * 100),
                'feature_4': 0.5 if data_packet['bid'] else 0,
                'feature_5': np.tanh((data_packet['price'] - data_packet['bid']) / (data_packet['ask'] - data_packet['bid']) if data_packet['ask'] != data_packet['bid'] else 0.5),
                'feature_6': 1 / (1 + data_packet['spread']),
                'feature_7': 0.5,  # ML placeholder
                'feature_8': np.tanh(data_packet['volume'] / 1e7)
            }
            
            # Calculate OMNI score
            omni_score = omni_engine.calculate_omni_score(features)
            
            # Update execution engine with latest market conditions
            market_conditions = {
                'spread': data_packet['spread'],
                'volatility': 0.01,  # Would calculate from buffer
                'liquidity': data_packet['volume'],
                'urgency': 0.5
            }
            
            # Store results
            data_packet['omni_score'] = omni_score
            data_packet['features'] = features
            
            return data_packet
            
        except Exception as e:
            logger.error(f"Error in real-time OMNI update: {str(e)}")
            return data_packet
    
    return update_omni_realtime