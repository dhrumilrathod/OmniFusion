"""
Ω₄: Execution-Aware Trade Function Engine

Complete implementation of execution-aware trading system that converts alpha predictions
into real-world trades while optimizing for slippage, liquidity, and volatility risk.

This module implements the full mathematical framework including:
- Trade Intensity Signal (TIS) calculation
- Execution Modifier Function (EMF) with market conditions
- Position Size Function (PSF) with capital constraints
- Dynamic threshold computation
- Order type selection logic
- Stop loss and take profit calculations
- Route scoring for optimal execution venues
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from enum import Enum
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OrderType(Enum):
    """Order execution types"""
    MARKET = "market"
    LIMIT = "limit"
    VWAP = "vwap"
    DARK_POOL = "dark_pool"
    ICEBERG = "iceberg"


class TradeSide(Enum):
    """Trading sides"""
    BUY = 1
    SELL = -1
    HOLD = 0


@dataclass
class MarketConditions:
    """Market condition parameters for execution adjustment"""
    spread: float  # Bid-ask spread
    volatility: float  # Rolling volatility (e.g., 5-min ATR)
    liquidity: float  # Liquidity percentile [0, 1]
    vix: float  # Market-level implied volatility
    volume: float  # Current volume
    depth: float  # Order book depth
    
    def __post_init__(self):
        """Validate market condition parameters"""
        if self.spread < 0:
            raise ValueError("Spread must be non-negative")
        if self.volatility < 0:
            raise ValueError("Volatility must be non-negative")
        if not 0 <= self.liquidity <= 1:
            raise ValueError("Liquidity must be between 0 and 1")


@dataclass
class RiskParameters:
    """Risk management parameters"""
    max_position_size: float
    capital_available: float
    risk_budget: float
    atr: float  # Average True Range for stop loss/take profit
    lambda_sl: float = 2.0  # Stop loss multiplier
    lambda_tp: float = 3.0  # Take profit multiplier
    
    def __post_init__(self):
        """Validate risk parameters"""
        if self.max_position_size <= 0:
            raise ValueError("Max position size must be positive")
        if self.capital_available <= 0:
            raise ValueError("Capital available must be positive")


@dataclass
class ExecutionThresholds:
    """Dynamic execution thresholds"""
    lambda_tau: float = 1.0  # Threshold scaling parameter
    theta_urgency: float = 0.8  # Urgency threshold for market orders
    theta_min: float = 0.2  # Minimum threshold for limit orders
    delta_liquidity: float = 0.3  # Liquidity threshold for routing
    eta_slippage: float = 0.05  # Maximum acceptable slippage


@dataclass
class TradeCommand:
    """Final trade execution command"""
    symbol: str
    side: TradeSide
    position_size: float
    order_type: OrderType
    price_level: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    route_score: float
    confidence: float
    timestamp: pd.Timestamp
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            'symbol': self.symbol,
            'side': self.side.value,
            'position_size': self.position_size,
            'order_type': self.order_type.value,
            'price_level': self.price_level,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'route_score': self.route_score,
            'confidence': self.confidence,
            'timestamp': self.timestamp.isoformat()
        }


class ExecutionEngine:
    """
    Ω₄: Complete Execution-Aware Trade Function Engine
    
    Implements the full mathematical framework for converting alpha predictions
    into executable trading commands with market microstructure considerations.
    """
    
    def __init__(self, 
                 epsilon: float = 1e-6,
                 thresholds: Optional[ExecutionThresholds] = None):
        """
        Initialize execution engine
        
        Args:
            epsilon: Small constant to prevent division by zero
            thresholds: Execution threshold parameters
        """
        self.epsilon = epsilon
        self.thresholds = thresholds or ExecutionThresholds()
        self.execution_history: List[TradeCommand] = []
        
        logger.info("Execution Engine initialized with comprehensive framework")
    
    def calculate_trade_intensity_signal(self, 
                                       alpha_prediction: float,
                                       omni_score: float) -> float:
        """
        Calculate Trade Intensity Signal (TIS)
        
        ρᵢ = σ(ŷᵢ · OMNI_t) where σ(z) = 1/(1 + e^(-z))
        
        Args:
            alpha_prediction: Raw alpha score from Ω₃
            omni_score: OMNI indicator confidence score
            
        Returns:
            Trade intensity signal ∈ (0, 1)
        """
        # Sigmoid-normalized alpha scaled by OMNI confidence
        z = alpha_prediction * omni_score
        rho = 1.0 / (1.0 + np.exp(-z))
        
        logger.debug(f"TIS calculation: α={alpha_prediction:.4f}, OMNI={omni_score:.4f}, ρ={rho:.4f}")
        return rho
    
    def calculate_execution_modifier(self, 
                                   trade_intensity: float,
                                   market_conditions: MarketConditions) -> float:
        """
        Calculate Execution Modifier Function (EMF)
        
        ψᵢ = ρᵢ · 1/(spread + ε) · (1 - volatility/(VIX + ε)) · liquidity
        
        Args:
            trade_intensity: TIS from calculate_trade_intensity_signal
            market_conditions: Current market condition parameters
            
        Returns:
            Execution-adjusted trade signal
        """
        spread_factor = 1.0 / (market_conditions.spread + self.epsilon)
        volatility_factor = 1.0 - (market_conditions.volatility / (market_conditions.vix + self.epsilon))
        liquidity_factor = market_conditions.liquidity
        
        # Ensure volatility factor is non-negative
        volatility_factor = max(0.0, volatility_factor)
        
        psi = trade_intensity * spread_factor * volatility_factor * liquidity_factor
        
        logger.debug(f"EMF calculation: ρ={trade_intensity:.4f}, "
                    f"spread_factor={spread_factor:.4f}, "
                    f"vol_factor={volatility_factor:.4f}, "
                    f"liq_factor={liquidity_factor:.4f}, "
                    f"ψ={psi:.4f}")
        
        return psi
    
    def calculate_position_size(self, 
                              execution_modifier: float,
                              risk_params: RiskParameters) -> float:
        """
        Calculate Position Size Function (PSF)
        
        Position_i = ψᵢ · MaxSize_i
        where MaxSize_i = min(CapitalAvailable, RiskBudget)
        
        Args:
            execution_modifier: EMF from calculate_execution_modifier
            risk_params: Risk management parameters
            
        Returns:
            Final position size
        """
        max_size = min(risk_params.capital_available, 
                      risk_params.risk_budget,
                      risk_params.max_position_size)
        
        position_size = execution_modifier * max_size
        
        logger.debug(f"Position sizing: ψ={execution_modifier:.4f}, "
                    f"max_size={max_size:.2f}, "
                    f"position={position_size:.2f}")
        
        return position_size
    
    def calculate_dynamic_threshold(self, 
                                  market_conditions: MarketConditions) -> float:
        """
        Calculate dynamic threshold based on market conditions
        
        τ_dynamic = λ_τ · (spread + volatility) / (liquidity + ε)
        
        Args:
            market_conditions: Current market conditions
            
        Returns:
            Dynamic threshold for trade decisions
        """
        numerator = market_conditions.spread + market_conditions.volatility
        denominator = market_conditions.liquidity + self.epsilon
        
        tau_dynamic = self.thresholds.lambda_tau * (numerator / denominator)
        
        logger.debug(f"Dynamic threshold: λ_τ={self.thresholds.lambda_tau}, "
                    f"spread={market_conditions.spread:.4f}, "
                    f"vol={market_conditions.volatility:.4f}, "
                    f"liq={market_conditions.liquidity:.4f}, "
                    f"τ={tau_dynamic:.4f}")
        
        return tau_dynamic
    
    def determine_trade_side(self, 
                           alpha_prediction: float,
                           dynamic_threshold: float) -> TradeSide:
        """
        Determine trading side based on prediction and threshold
        
        Args:
            alpha_prediction: Raw alpha prediction
            dynamic_threshold: Market-adjusted threshold
            
        Returns:
            Trading side (BUY, SELL, HOLD)
        """
        if alpha_prediction > dynamic_threshold:
            return TradeSide.BUY
        elif alpha_prediction < -dynamic_threshold:
            return TradeSide.SELL
        else:
            return TradeSide.HOLD
    
    def calculate_confidence_metrics(self, 
                                   alpha_prediction: float,
                                   market_conditions: MarketConditions,
                                   omni_score: float) -> Dict[str, float]:
        """
        Calculate comprehensive confidence metrics
        
        Args:
            alpha_prediction: Raw alpha prediction
            market_conditions: Market conditions
            omni_score: OMNI score
            
        Returns:
            Dictionary of confidence metrics
        """
        # Raw confidence (margin magnitude)
        confidence_raw = abs(alpha_prediction)
        
        # Execution-aware confidence adjustment
        confidence_adjusted = (confidence_raw / (market_conditions.spread + self.epsilon) * 
                             (1 - market_conditions.volatility / (market_conditions.vix + self.epsilon)) *
                             market_conditions.liquidity)
        
        # OMNI-fusion confidence
        confidence_omni = confidence_raw * omni_score
        
        # Trade weight for execution
        trade_weight = confidence_adjusted / (market_conditions.spread + self.epsilon)
        
        return {
            'confidence_raw': confidence_raw,
            'confidence_adjusted': confidence_adjusted,
            'confidence_omni': confidence_omni,
            'trade_weight': trade_weight
        }
    
    def select_order_type(self, 
                         alpha_prediction: float,
                         market_conditions: MarketConditions,
                         confidence_metrics: Dict[str, float]) -> OrderType:
        """
        Select optimal order type based on conditions
        
        Args:
            alpha_prediction: Raw alpha prediction
            market_conditions: Market conditions
            confidence_metrics: Calculated confidence metrics
            
        Returns:
            Optimal order type for execution
        """
        alpha_abs = abs(alpha_prediction)
        
        # Market order if high urgency and good liquidity
        if (alpha_abs > self.thresholds.theta_urgency and 
            market_conditions.liquidity > self.thresholds.delta_liquidity):
            return OrderType.MARKET
        
        # Limit order for moderate signals
        elif (self.thresholds.theta_min < alpha_abs <= self.thresholds.theta_urgency):
            return OrderType.LIMIT
        
        # Dark pool or VWAP for low liquidity or high slippage risk
        elif (market_conditions.liquidity < self.thresholds.delta_liquidity or
              market_conditions.spread > self.thresholds.eta_slippage):
            # Choose between dark pool and VWAP based on size
            if confidence_metrics['trade_weight'] > 0.5:
                return OrderType.VWAP
            else:
                return OrderType.DARK_POOL
        
        # Default to limit order
        return OrderType.LIMIT
    
    def calculate_stop_loss_take_profit(self, 
                                      entry_price: float,
                                      trade_side: TradeSide,
                                      risk_params: RiskParameters) -> Tuple[Optional[float], Optional[float]]:
        """
        Calculate stop loss and take profit levels using ATR
        
        Args:
            entry_price: Entry price for the trade
            trade_side: Direction of the trade
            risk_params: Risk parameters including ATR
            
        Returns:
            Tuple of (stop_loss, take_profit)
        """
        if trade_side == TradeSide.HOLD:
            return None, None
        
        # For long positions
        if trade_side == TradeSide.BUY:
            stop_loss = entry_price - (risk_params.lambda_sl * risk_params.atr)
            take_profit = entry_price + (risk_params.lambda_tp * risk_params.atr)
        
        # For short positions
        else:  # TradeSide.SELL
            stop_loss = entry_price + (risk_params.lambda_sl * risk_params.atr)
            take_profit = entry_price - (risk_params.lambda_tp * risk_params.atr)
        
        logger.debug(f"Risk levels: entry={entry_price:.4f}, "
                    f"SL={stop_loss:.4f}, TP={take_profit:.4f}")
        
        return stop_loss, take_profit
    
    def calculate_route_score(self, 
                            confidence_adjusted: float,
                            venue_alpha: float = 1.0) -> float:
        """
        Calculate routing score for execution venue selection
        
        Args:
            confidence_adjusted: Execution-adjusted confidence
            venue_alpha: Venue-specific alpha factor
            
        Returns:
            Route score for venue prioritization
        """
        return confidence_adjusted * venue_alpha
    
    def generate_trade_command(self,
                             symbol: str,
                             alpha_prediction: float,
                             omni_score: float,
                             market_conditions: MarketConditions,
                             risk_params: RiskParameters,
                             entry_price: float,
                             venue_alpha: float = 1.0) -> Optional[TradeCommand]:
        """
        Complete trade command generation pipeline
        
        Args:
            symbol: Trading symbol
            alpha_prediction: Raw alpha prediction from Ω₃
            omni_score: OMNI indicator score
            market_conditions: Current market conditions
            risk_params: Risk management parameters
            entry_price: Current market price for entry
            venue_alpha: Venue-specific factor
            
        Returns:
            Complete trade command or None if no trade
        """
        try:
            # Step 1: Calculate Trade Intensity Signal
            trade_intensity = self.calculate_trade_intensity_signal(alpha_prediction, omni_score)
            
            # Step 2: Apply Execution Modifier
            execution_modifier = self.calculate_execution_modifier(trade_intensity, market_conditions)
            
            # Step 3: Calculate Position Size
            position_size = self.calculate_position_size(execution_modifier, risk_params)
            
            # Step 4: Determine Dynamic Threshold and Trade Side
            dynamic_threshold = self.calculate_dynamic_threshold(market_conditions)
            trade_side = self.determine_trade_side(alpha_prediction, dynamic_threshold)
            
            # Skip if no trade signal
            if trade_side == TradeSide.HOLD or position_size < self.epsilon:
                logger.info(f"No trade generated: side={trade_side}, size={position_size:.4f}")
                return None
            
            # Step 5: Calculate Confidence Metrics
            confidence_metrics = self.calculate_confidence_metrics(
                alpha_prediction, market_conditions, omni_score)
            
            # Step 6: Select Order Type
            order_type = self.select_order_type(alpha_prediction, market_conditions, confidence_metrics)
            
            # Step 7: Calculate Stop Loss and Take Profit
            stop_loss, take_profit = self.calculate_stop_loss_take_profit(
                entry_price, trade_side, risk_params)
            
            # Step 8: Calculate Route Score
            route_score = self.calculate_route_score(confidence_metrics['confidence_adjusted'], venue_alpha)
            
            # Step 9: Determine Price Level for Limit Orders
            price_level = None
            if order_type == OrderType.LIMIT:
                # For limit orders, adjust price based on spread and urgency
                spread_adjustment = market_conditions.spread * 0.5  # Take half spread
                if trade_side == TradeSide.BUY:
                    price_level = entry_price - spread_adjustment
                else:
                    price_level = entry_price + spread_adjustment
            
            # Create trade command
            trade_command = TradeCommand(
                symbol=symbol,
                side=trade_side,
                position_size=position_size,
                order_type=order_type,
                price_level=price_level,
                stop_loss=stop_loss,
                take_profit=take_profit,
                route_score=route_score,
                confidence=confidence_metrics['confidence_adjusted'],
                timestamp=pd.Timestamp.now()
            )
            
            # Store in execution history
            self.execution_history.append(trade_command)
            
            logger.info(f"Trade command generated: {symbol} {trade_side.name} "
                       f"{position_size:.2f} @ {order_type.name}")
            
            return trade_command
            
        except Exception as e:
            logger.error(f"Error generating trade command: {str(e)}")
            return None
    
    def get_execution_statistics(self) -> Dict[str, Union[int, float]]:
        """
        Get execution engine statistics
        
        Returns:
            Dictionary of execution statistics
        """
        if not self.execution_history:
            return {'total_trades': 0}
        
        trades_df = pd.DataFrame([cmd.to_dict() for cmd in self.execution_history])
        
        stats = {
            'total_trades': len(self.execution_history),
            'buy_trades': len(trades_df[trades_df['side'] == 1]),
            'sell_trades': len(trades_df[trades_df['side'] == -1]),
            'avg_position_size': trades_df['position_size'].mean(),
            'avg_confidence': trades_df['confidence'].mean(),
            'avg_route_score': trades_df['route_score'].mean(),
            'market_orders': len(trades_df[trades_df['order_type'] == 'market']),
            'limit_orders': len(trades_df[trades_df['order_type'] == 'limit']),
            'vwap_orders': len(trades_df[trades_df['order_type'] == 'vwap']),
            'dark_pool_orders': len(trades_df[trades_df['order_type'] == 'dark_pool'])
        }
        
        return stats
    
    def reset_history(self):
        """Reset execution history"""
        self.execution_history.clear()
        logger.info("Execution history reset")


def create_sample_market_conditions() -> MarketConditions:
    """Create sample market conditions for testing"""
    return MarketConditions(
        spread=0.001,  # 10 basis points
        volatility=0.02,  # 2% volatility
        liquidity=0.7,  # 70th percentile liquidity
        vix=20.0,  # VIX level
        volume=1000000,  # Volume
        depth=50000  # Order book depth
    )


def create_sample_risk_parameters() -> RiskParameters:
    """Create sample risk parameters for testing"""
    return RiskParameters(
        max_position_size=10000,
        capital_available=100000,
        risk_budget=5000,
        atr=0.015,  # 1.5% ATR
        lambda_sl=2.0,
        lambda_tp=3.0
    )


if __name__ == "__main__":
    # Example usage
    engine = ExecutionEngine()
    
    # Sample inputs
    market_conditions = create_sample_market_conditions()
    risk_params = create_sample_risk_parameters()
    
    # Generate trade command
    trade_cmd = engine.generate_trade_command(
        symbol="AAPL",
        alpha_prediction=0.6,  # Strong buy signal
        omni_score=0.8,  # High OMNI confidence
        market_conditions=market_conditions,
        risk_params=risk_params,
        entry_price=150.00,
        venue_alpha=1.2
    )
    
    if trade_cmd:
        print("Generated Trade Command:")
        for key, value in trade_cmd.to_dict().items():
            print(f"  {key}: {value}")
    
    # Print execution statistics
    stats = engine.get_execution_statistics()
    print("\nExecution Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")