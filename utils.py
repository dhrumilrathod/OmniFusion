import plotly.graph_objects as go
import plotly.express as px
import numpy as np

def format_number(num, precision=2):
    """Format number with appropriate precision"""
    if abs(num) >= 1e9:
        return f"{num/1e9:.{precision}f}B"
    elif abs(num) >= 1e6:
        return f"{num/1e6:.{precision}f}M"
    elif abs(num) >= 1e3:
        return f"{num/1e3:.{precision}f}K"
    else:
        return f"{num:.{precision}f}"

def create_gauge_chart(value, title="Gauge", min_val=0, max_val=1):
    """Create a gauge chart for displaying scores"""
    
    # Determine color based on value
    if value >= 0.7:
        color = "green"
    elif value >= 0.6:
        color = "lightgreen"
    elif value >= 0.4:
        color = "yellow"
    elif value >= 0.3:
        color = "orange"
    else:
        color = "red"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': 0.5},
        gauge = {
            'axis': {'range': [None, max_val]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 0.3], 'color': "lightgray"},
                {'range': [0.3, 0.7], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 0.9
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def create_domain_breakdown(domain_values):
    """Create domain breakdown visualization"""
    
    domain_names = [
        "Price Action", "Volume", "Fundamentals", "Quantitative",
        "Order Flow", "Sentiment", "Liquidity", "ML Predictions", "Behavioral"
    ]
    
    values = list(domain_values.values())
    
    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=domain_names,
            y=values,
            marker_color=px.colors.qualitative.Set3[:len(values)],
            text=[f"{v:.3f}" for v in values],
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title="OMNI Domain Contributions",
        xaxis_title="Intelligence Domain",
        yaxis_title="Contribution Value",
        xaxis_tickangle=-45,
        height=400
    )
    
    return fig

def create_correlation_heatmap(correlation_matrix, labels=None):
    """Create correlation heatmap"""
    
    if labels is None:
        labels = [f"Feature {i}" for i in range(len(correlation_matrix))]
    
    fig = px.imshow(
        correlation_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        labels=dict(x="Features", y="Features", color="Correlation")
    )
    
    fig.update_xaxes(
        tickmode='array',
        tickvals=list(range(len(labels))),
        ticktext=labels
    )
    
    fig.update_yaxes(
        tickmode='array',
        tickvals=list(range(len(labels))),
        ticktext=labels
    )
    
    return fig

def create_time_series_plot(dates, values, title="Time Series", color="blue"):
    """Create time series plot"""
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=values,
        mode='lines',
        name=title,
        line=dict(color=color, width=2)
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Value",
        hovermode='x unified'
    )
    
    return fig

def create_distribution_plot(values, title="Distribution"):
    """Create distribution plot"""
    
    fig = go.Figure(data=[go.Histogram(x=values, nbinsx=30)])
    
    fig.update_layout(
        title=title,
        xaxis_title="Value",
        yaxis_title="Frequency"
    )
    
    return fig

def calculate_performance_metrics(returns):
    """Calculate performance metrics from returns"""
    
    if len(returns) == 0:
        return {}
    
    total_return = np.prod(1 + returns) - 1
    annualized_return = (1 + total_return) ** (252 / len(returns)) - 1
    volatility = np.std(returns) * np.sqrt(252)
    sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
    
    # Maximum drawdown
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - running_max) / running_max
    max_drawdown = np.min(drawdowns)
    
    return {
        'total_return': total_return * 100,
        'annualized_return': annualized_return * 100,
        'volatility': volatility * 100,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown * 100
    }

def create_risk_return_scatter(returns_list, volatility_list, labels=None):
    """Create risk-return scatter plot"""
    
    if labels is None:
        labels = [f"Strategy {i}" for i in range(len(returns_list))]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=volatility_list,
        y=returns_list,
        mode='markers+text',
        text=labels,
        textposition="top center",
        marker=dict(size=10, color='blue')
    ))
    
    fig.update_layout(
        title="Risk-Return Analysis",
        xaxis_title="Volatility (%)",
        yaxis_title="Return (%)",
        showlegend=False
    )
    
    return fig

def create_drawdown_plot(equity_curve):
    """Create drawdown plot"""
    
    # Calculate drawdowns
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_max) / running_max * 100
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        y=drawdowns,
        fill='tonexty',
        mode='lines',
        name='Drawdown',
        line=dict(color='red'),
        fillcolor='rgba(255, 0, 0, 0.3)'
    ))
    
    fig.update_layout(
        title="Drawdown Analysis",
        xaxis_title="Time",
        yaxis_title="Drawdown (%)",
        yaxis=dict(tickformat='.1%')
    )
    
    return fig

def format_latex_equation(equation_str):
    """Format LaTeX equation for display"""
    # Remove extra whitespace and format
    formatted = equation_str.strip()
    
    # Add proper spacing around operators
    formatted = formatted.replace('+', ' + ')
    formatted = formatted.replace('-', ' - ')
    formatted = formatted.replace('=', ' = ')
    
    # Clean up multiple spaces
    formatted = ' '.join(formatted.split())
    
    return formatted
