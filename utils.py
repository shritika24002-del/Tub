import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional
import seaborn as sns

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive evaluation metrics.
    """
    # Handle potential NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) == 0:
        return {
            'rmse': float('inf'),
            'mae': float('inf'),
            'r2': -float('inf'),
            'mape': float('inf'),
            'bias': float('inf'),
            'normalized_rmse': float('inf')
        }
    
    metrics = {
        'rmse': np.sqrt(mean_squared_error(y_true_clean, y_pred_clean)),
        'mae': mean_absolute_error(y_true_clean, y_pred_clean),
        'r2': r2_score(y_true_clean, y_pred_clean),
        'mape': np.mean(np.abs((y_true_clean - y_pred_clean) / (y_true_clean + 1e-8))) * 100,
        'bias': np.mean(y_pred_clean - y_true_clean),
        'normalized_rmse': np.sqrt(mean_squared_error(y_true_clean, y_pred_clean)) / np.mean(y_true_clean) * 100
    }
    
    return metrics

def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, 
                    title: str = "Predictions vs Actual", 
                    show_metrics: bool = True) -> go.Figure:
    """
    Create interactive scatter plot of predictions vs actual values.
    """
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)
    
    # Create scatter plot
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred,
        mode='markers',
        name='Predictions',
        opacity=0.6,
        marker=dict(
            size=5,
            color=np.abs(y_true - y_pred),  # Color by error magnitude
            colorscale='Viridis',
            colorbar=dict(title="Absolute Error"),
            showscale=True
        ),
        hovertemplate='<b>Actual:</b> %{x:.2f}<br><b>Predicted:</b> %{y:.2f}<br><b>Error:</b> %{marker.color:.2f}<extra></extra>'
    ))
    
    # Add perfect prediction line
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    
    # Update layout
    title_text = title
    if show_metrics:
        title_text += f"<br><span style='font-size: 12px;'>RMSE: {metrics['rmse']:.3f} | MAE: {metrics['mae']:.3f} | R²: {metrics['r2']:.3f}</span>"
    
    fig.update_layout(
        title=title_text,
        xaxis_title="Actual Power (kW)",
        yaxis_title="Predicted Power (kW)",
        width=600,
        height=500,
        showlegend=True
    )
    
    return fig

def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """
    Create residual analysis plots.
    """
    residuals = y_pred - y_true
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Residuals vs Predicted',
            'Residual Distribution',
            'Q-Q Plot',
            'Residuals vs Time (if sequential)'
        ),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Residuals vs Predicted
    fig.add_trace(
        go.Scatter(x=y_pred, y=residuals, mode='markers', name='Residuals', opacity=0.6),
        row=1, col=1
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
    
    # Residual histogram
    fig.add_trace(
        go.Histogram(x=residuals, nbinsx=30, name='Distribution'),
        row=1, col=2
    )
    
    # Q-Q plot (simplified)
    sorted_residuals = np.sort(residuals)
    theoretical_quantiles = np.linspace(-3, 3, len(sorted_residuals))
    fig.add_trace(
        go.Scatter(x=theoretical_quantiles, y=sorted_residuals, mode='markers', name='Q-Q'),
        row=2, col=1
    )
    
    # Residuals over time (assuming sequential data)
    time_index = np.arange(len(residuals))
    fig.add_trace(
        go.Scatter(x=time_index, y=residuals, mode='lines+markers', name='Time Series'),
        row=2, col=2
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=2)
    
    fig.update_layout(height=800, showlegend=False, title_text="Residual Analysis")
    
    return fig

def plot_training_history(train_losses: List[float], val_losses: List[float]) -> go.Figure:
    """
    Plot training history with loss curves.
    """
    epochs = list(range(1, len(train_losses) + 1))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=epochs,
        y=train_losses,
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=epochs,
        y=val_losses,
        mode='lines+markers',
        name='Validation Loss',
        line=dict(color='red')
    ))
    
    fig.update_layout(
        title="Training History",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        yaxis_type="log",  # Log scale for better visualization
        hovermode='x unified'
    )
    
    return fig

def plot_turbine_performance(predictions: np.ndarray, targets: np.ndarray, 
                           turbine_ids: List[int]) -> go.Figure:
    """
    Plot per-turbine performance analysis.
    """
    # Calculate per-turbine metrics
    unique_turbines = np.unique(turbine_ids)
    turbine_metrics = []
    
    for turbine_id in unique_turbines:
        mask = np.array(turbine_ids) == turbine_id
        turbine_pred = predictions[mask]
        turbine_target = targets[mask]
        
        if len(turbine_pred) > 0:
            metrics = calculate_metrics(turbine_target, turbine_pred)
            metrics['turbine_id'] = turbine_id
            turbine_metrics.append(metrics)
    
    df_metrics = pd.DataFrame(turbine_metrics)
    
    # Create subplots for different metrics
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('RMSE by Turbine', 'MAE by Turbine', 'R² by Turbine', 'MAPE by Turbine')
    )
    
    # RMSE
    fig.add_trace(
        go.Bar(x=df_metrics['turbine_id'], y=df_metrics['rmse'], name='RMSE'),
        row=1, col=1
    )
    
    # MAE
    fig.add_trace(
        go.Bar(x=df_metrics['turbine_id'], y=df_metrics['mae'], name='MAE'),
        row=1, col=2
    )
    
    # R²
    fig.add_trace(
        go.Bar(x=df_metrics['turbine_id'], y=df_metrics['r2'], name='R²'),
        row=2, col=1
    )
    
    # MAPE
    fig.add_trace(
        go.Bar(x=df_metrics['turbine_id'], y=df_metrics['mape'], name='MAPE'),
        row=2, col=2
    )
    
    fig.update_layout(height=800, showlegend=False, title_text="Per-Turbine Performance Analysis")
    
    return fig

def plot_power_curve_analysis(wind_speeds: np.ndarray, actual_power: np.ndarray, 
                             predicted_power: np.ndarray) -> go.Figure:
    """
    Analyze model predictions against power curve.
    """
    # Bin wind speeds
    wind_bins = np.arange(0, 26, 1)  # 0-25 m/s in 1 m/s bins
    binned_actual = []
    binned_predicted = []
    bin_centers = []
    
    for i in range(len(wind_bins) - 1):
        mask = (wind_speeds >= wind_bins[i]) & (wind_speeds < wind_bins[i + 1])
        if np.sum(mask) > 0:
            binned_actual.append(np.mean(actual_power[mask]))
            binned_predicted.append(np.mean(predicted_power[mask]))
            bin_centers.append((wind_bins[i] + wind_bins[i + 1]) / 2)
    
    fig = go.Figure()
    
    # Actual power curve
    fig.add_trace(go.Scatter(
        x=bin_centers,
        y=binned_actual,
        mode='lines+markers',
        name='Actual Power Curve',
        line=dict(color='blue', width=3)
    ))
    
    # Predicted power curve
    fig.add_trace(go.Scatter(
        x=bin_centers,
        y=binned_predicted,
        mode='lines+markers',
        name='Predicted Power Curve',
        line=dict(color='red', width=3, dash='dash')
    ))
    
    # Scatter plot of all data points
    fig.add_trace(go.Scatter(
        x=wind_speeds,
        y=actual_power,
        mode='markers',
        name='Actual Data',
        opacity=0.3,
        marker=dict(size=3, color='blue')
    ))
    
    fig.add_trace(go.Scatter(
        x=wind_speeds,
        y=predicted_power,
        mode='markers',
        name='Predicted Data',
        opacity=0.3,
        marker=dict(size=3, color='red')
    ))
    
    fig.update_layout(
        title="Power Curve Analysis",
        xaxis_title="Wind Speed (m/s)",
        yaxis_title="Power (kW)",
        hovermode='x unified'
    )
    
    return fig

def calculate_turbine_distances(turbine_specs: pd.DataFrame) -> np.ndarray:
    """
    Calculate distances between all turbines.
    """
    from math import radians, cos, sin, asin, sqrt
    
    def haversine(lon1, lat1, lon2, lat2):
        """Calculate great circle distance between two points."""
        lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        r = 6371  # Radius of earth in kilometers
        return c * r
    
    coords = turbine_specs[['lat', 'long']].values
    n_turbines = len(coords)
    distances = np.zeros((n_turbines, n_turbines))
    
    for i in range(n_turbines):
        for j in range(n_turbines):
            if i != j:
                distances[i, j] = haversine(
                    coords[i, 1], coords[i, 0],  # lon1, lat1
                    coords[j, 1], coords[j, 0]   # lon2, lat2
                )
    
    return distances

def analyze_spatial_correlations(predictions: np.ndarray, turbine_specs: pd.DataFrame) -> Dict:
    """
    Analyze spatial correlations in prediction errors.
    """
    distances = calculate_turbine_distances(turbine_specs)
    
    # Calculate prediction errors for each turbine
    errors = np.abs(predictions)  # Simplified - actual errors would need targets
    
    # Calculate correlation vs distance
    correlation_analysis = {
        'distances': distances,
        'errors': errors,
        'spatial_correlation': np.corrcoef(errors) if len(errors) > 1 else np.array([[1.0]])
    }
    
    return correlation_analysis

def create_feature_importance_plot(model: torch.nn.Module, feature_names: List[str]) -> go.Figure:
    """
    Create feature importance visualization (simplified version).
    """
    # This is a simplified version - proper feature importance would require
    # techniques like SHAP, permutation importance, etc.
    
    # Mock importance values for demonstration
    importance_values = np.random.rand(len(feature_names))
    importance_values = importance_values / importance_values.sum()  # Normalize
    
    fig = go.Figure(data=[
        go.Bar(x=feature_names, y=importance_values)
    ])
    
    fig.update_layout(
        title="Feature Importance (Simplified)",
        xaxis_title="Features",
        yaxis_title="Importance",
        xaxis_tickangle=-45
    )
    
    return fig

def export_results(predictions: np.ndarray, targets: np.ndarray, 
                  turbine_ids: List[int], timestamps: List, 
                  filename: str = "turbine_predictions.csv"):
    """
    Export prediction results to CSV.
    """
    results_df = pd.DataFrame({
        'timestamp': timestamps,
        'turbine_id': turbine_ids,
        'actual_power': targets,
        'predicted_power': predictions,
        'absolute_error': np.abs(predictions - targets),
        'relative_error': np.abs(predictions - targets) / (targets + 1e-8) * 100
    })
    
    results_df.to_csv(filename, index=False)
    print(f"Results exported to {filename}")
    
    return results_df
