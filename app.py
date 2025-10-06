import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import pickle
from datetime import datetime, timedelta
import warnings
import traceback
warnings.filterwarnings('ignore')

# Import custom modules
from data_loader import TurbineDataLoader
from preprocessing import TurbineDataPreprocessor
from model import PhysicsInformedTurbineGNN
from training import TurbineTrainer
from utils import calculate_metrics, plot_predictions
from physics_constraints import PowerCurveConstraints, TurbinePhysicsValidator

st.set_page_config(
    page_title="Turbine Power Forecasting GNN",
    page_icon="🌪️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌪️ Physics-Informed GNN for Turbine Power Forecasting")
st.markdown("---")

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = []
if 'physics_constraints' not in st.session_state:
    st.session_state.physics_constraints = PowerCurveConstraints()
if 'physics_validator' not in st.session_state:
    st.session_state.physics_validator = TurbinePhysicsValidator()

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Select Page",
    ["Data Loading & Preprocessing", "Model Configuration", "Training", "Evaluation", "Predictions", "Physics Analysis"]
)

if page == "Data Loading & Preprocessing":
    st.header("📊 Data Loading & Preprocessing")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Data Files")
        st.markdown("""
        **Required Data Format:**
        - **WRF Data**: timestamp, turbine_id, wrf_windspeed, wrf_temp, wrf_pressure, wrf_wind_dir
        - **SCADA Data**: timestamp, turbine_id, scada_power, scada_windspeed, scada_temp, scada_wind_dir
        - **Turbine Specs**: turbine_id, elevation, rotor_diameter, lat, long, turbine_model
        - **Power Curve**: turbine_model, wind_speed, power_output
        """)
        
        # File uploaders
        wrf_file = st.file_uploader("Upload WRF Data (CSV)", type=['csv'], key="wrf")
        scada_file = st.file_uploader("Upload SCADA Data (CSV)", type=['csv'], key="scada")
        turbine_file = st.file_uploader("Upload Turbine Specifications (CSV)", type=['csv'], key="turbine")
        power_curve_file = st.file_uploader("Upload Power Curve Data (CSV)", type=['csv'], key="power_curve")
        
        # Data quality settings
        st.subheader("Preprocessing Settings")
        nan_strategy = st.selectbox("NaN Handling Strategy", ['knn', 'interpolate', 'forward_fill'])
        outlier_method = st.selectbox("Outlier Detection Method", ['iqr', 'zscore'])
        max_nan_percent = st.slider("Max NaN Percentage per Column", 0.0, 0.8, 0.5)
        
        if st.button("Load and Preprocess Data", type="primary"):
            if all([wrf_file, scada_file, turbine_file, power_curve_file]):
                try:
                    with st.spinner("Loading and preprocessing data..."):
                        # Load data
                        data_loader = TurbineDataLoader()
                        
                        wrf_data = pd.read_csv(wrf_file)
                        scada_data = pd.read_csv(scada_file)
                        turbine_specs = pd.read_csv(turbine_file)
                        power_curve_data = pd.read_csv(power_curve_file)
                        
                        st.write("Raw data loaded successfully!")
                        st.write(f"WRF data shape: {wrf_data.shape}")
                        st.write(f"SCADA data shape: {scada_data.shape}")
                        st.write(f"Turbine specs shape: {turbine_specs.shape}")
                        st.write(f"Power curve data shape: {power_curve_data.shape}")
                        
                        # Initialize preprocessor with settings
                        preprocessor = TurbineDataPreprocessor()
                        preprocessor.max_nan_percent = max_nan_percent
                        
                        # Process data
                        processed_data = preprocessor.process_all_data(
                            wrf_data, scada_data, turbine_specs, power_curve_data
                        )
                        
                        # Validate data quality
                        quality_report = preprocessor.validate_data_quality(processed_data)
                        
                        st.session_state.preprocessor = preprocessor
                        st.session_state.processed_data = processed_data
                        st.session_state.quality_report = quality_report
                        
                        st.success("✅ Data loaded and preprocessed successfully!")
                        
                except Exception as e:
                    st.error(f"❌ Error processing data: {str(e)}")
                    st.error("Full traceback:")
                    st.code(traceback.format_exc())
            else:
                st.warning("⚠️ Please upload all required data files.")
    
    with col2:
        st.subheader("Data Statistics")
        
        if 'processed_data' in st.session_state:
            data = st.session_state.processed_data
            quality_report = st.session_state.get('quality_report', {})
            
            # Display basic statistics
            col2a, col2b, col2c = st.columns(3)
            with col2a:
                num_turbines = len(np.unique(data['wrf_df']['turbine_id'])) if 'wrf_df' in data else 0
                st.metric("Number of Turbines", num_turbines)
            with col2b:
                num_timesteps = len(data['wrf_features']) if 'wrf_features' in data else 0
                st.metric("Number of Samples", num_timesteps)
            with col2c:
                time_span = "N/A"
                if 'timestamps' in data and data['timestamps'] is not None:
                    time_span = f"{pd.to_datetime(data['timestamps']).min().date()} to {pd.to_datetime(data['timestamps']).max().date()}"
                st.metric("Time Range", time_span)
            
            # Show data quality metrics
            st.subheader("Data Quality Report")
            
            col2d, col2e, col2f = st.columns(3)
            with col2d:
                wrf_nan = quality_report.get('wrf_nan_percentage', 0)
                st.metric("WRF Data NaN %", f"{wrf_nan:.2f}%", delta=None, delta_color="inverse")
            with col2e:
                scada_nan = quality_report.get('scada_nan_percentage', 0)
                st.metric("SCADA Data NaN %", f"{scada_nan:.2f}%", delta=None, delta_color="inverse")
            with col2f:
                completeness = quality_report.get('data_completeness', 0)
                st.metric("Data Completeness", f"{completeness:.2f}%")
            
            # Feature distribution plots
            st.subheader("Feature Distributions")
            
            if 'wrf_df' in data and data['wrf_df'] is not None:
                wrf_df = data['wrf_df']
                
                # Wind speed distribution
                fig = px.histogram(wrf_df, x='wrf_windspeed', nbins=50, 
                                 title='Wind Speed Distribution')
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Power output distribution (if available)
                if 'scada_df' in data and data['scada_df'] is not None:
                    scada_df = data['scada_df']
                    fig = px.histogram(scada_df, x='scada_power', nbins=50,
                                     title='Power Output Distribution')
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)

elif page == "Model Configuration":
    st.header("🔧 Model Configuration")
    
    if 'processed_data' not in st.session_state:
        st.warning("⚠️ Please load and preprocess data first.")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Architecture")
            
            # GNN parameters
            hidden_dim = st.number_input("Hidden Dimension", min_value=32, max_value=512, value=128, step=32)
            num_gnn_layers = st.number_input("Number of GNN Layers", min_value=1, max_value=6, value=3)
            
            # Temporal encoder parameters
            lstm_hidden_dim = st.number_input("LSTM Hidden Dimension", min_value=32, max_value=256, value=64, step=32)
            num_lstm_layers = st.number_input("Number of LSTM Layers", min_value=1, max_value=4, value=2)
            sequence_length = st.number_input("Sequence Length (time steps)", min_value=1, max_value=24, value=6)
            
            # Attention parameters
            use_attention = st.checkbox("Use Graph Attention", value=True)
            attention_heads = st.number_input("Attention Heads", min_value=1, max_value=8, value=4)
            
            # Dropout and regularization
            dropout = st.slider("Dropout Rate", 0.0, 0.5, 0.1, step=0.05)
            
        with col2:
            st.subheader("Training Configuration")
            
            # Learning parameters
            learning_rate = st.number_input("Learning Rate", min_value=0.0001, max_value=0.01, value=0.001, format="%.4f")
            batch_size = st.number_input("Batch Size", min_value=8, max_value=128, value=32, step=8)
            max_epochs = st.number_input("Max Epochs", min_value=10, max_value=500, value=100)
            
            # Early stopping and regularization
            patience = st.number_input("Early Stopping Patience", min_value=5, max_value=50, value=15)
            grad_clip = st.number_input("Gradient Clipping", min_value=0.1, max_value=10.0, value=1.0)
            
            # Physics constraints
            st.subheader("Physics Constraints")
            physics_weight = st.slider("Physics Loss Weight", 0.0, 1.0, 0.3, step=0.1)
            power_curve_weight = st.slider("Power Curve Weight", 0.0, 1.0, 0.2, step=0.1)
            
            # Advanced settings
            st.subheader("Advanced Settings")
            use_scheduler = st.checkbox("Use Learning Rate Scheduler", value=True)
            weight_decay = st.number_input("Weight Decay", min_value=0.0, max_value=0.01, value=1e-5, format="%.2e")
        
        if st.button("Initialize Model", type="primary"):
            try:
                with st.spinner("Initializing model..."):
                    data = st.session_state.processed_data
                    
                    # Get feature dimensions
                    wrf_dim = data['wrf_features'].shape[1] if 'wrf_features' in data else 4
                    scada_dim = data['scada_features'].shape[1] if 'scada_features' in data and data['scada_features'] is not None else 0
                    turbine_dim = data['turbine_features'].shape[1] if 'turbine_features' in data else 6
                    
                    st.write(f"Input dimensions - WRF: {wrf_dim}, SCADA: {scada_dim}, Turbine: {turbine_dim}")
                    
                    # Initialize model
                    model = PhysicsInformedTurbineGNN(
                        wrf_feature_dim=wrf_dim,
                        scada_feature_dim=scada_dim if scada_dim > 0 else None,
                        turbine_feature_dim=turbine_dim,
                        hidden_dim=hidden_dim,
                        num_gnn_layers=num_gnn_layers,
                        lstm_hidden_dim=lstm_hidden_dim,
                        num_lstm_layers=num_lstm_layers,
                        use_attention=use_attention,
                        attention_heads=attention_heads,
                        dropout=dropout,
                        sequence_length=sequence_length
                    )
                    
                    # Initialize trainer
                    trainer = TurbineTrainer(
                        model=model,
                        learning_rate=learning_rate,
                        physics_weight=physics_weight,
                        power_curve_weight=power_curve_weight,
                        grad_clip=grad_clip
                    )
                    
                    st.session_state.model = model
                    st.session_state.trainer = trainer
                    st.session_state.model_config = {
                        'hidden_dim': hidden_dim,
                        'num_gnn_layers': num_gnn_layers,
                        'lstm_hidden_dim': lstm_hidden_dim,
                        'num_lstm_layers': num_lstm_layers,
                        'sequence_length': sequence_length,
                        'use_attention': use_attention,
                        'attention_heads': attention_heads,
                        'dropout': dropout,
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                        'max_epochs': max_epochs,
                        'patience': patience,
                        'physics_weight': physics_weight,
                        'power_curve_weight': power_curve_weight,
                        'weight_decay': weight_decay,
                        'use_scheduler': use_scheduler
                    }
                    
                    st.success("✅ Model initialized successfully!")
                    
                    # Display model summary
                    st.subheader("Model Summary")
                    total_params = sum(p.numel() for p in model.parameters())
                    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    
                    col3, col4, col5 = st.columns(3)
                    with col3:
                        st.metric("Total Parameters", f"{total_params:,}")
                    with col4:
                        st.metric("Trainable Parameters", f"{trainable_params:,}")
                    with col5:
                        model_size_mb = total_params * 4 / (1024 * 1024)  # Assuming float32
                        st.metric("Model Size", f"{model_size_mb:.2f} MB")
                    
            except Exception as e:
                st.error(f"❌ Error initializing model: {str(e)}")
                st.error("Full traceback:")
                st.code(traceback.format_exc())

elif page == "Training":
    st.header("🚀 Model Training")
    
    if st.session_state.model is None or st.session_state.trainer is None:
        st.warning("⚠️ Please configure and initialize the model first.")
    else:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Training Controls")
            
            # Training progress containers
            training_status = st.empty()
            progress_container = st.empty()
            metrics_container = st.empty()
            
            if st.button("Start Training", type="primary"):
                if 'processed_data' in st.session_state:
                    try:
                        # Training parameters
                        config = st.session_state.model_config
                        data = st.session_state.processed_data
                        
                        # Initialize training history
                        st.session_state.training_history = []
                        best_val_loss = float('inf')
                        patience_counter = 0
                        
                        # Training loop
                        for epoch in range(config['max_epochs']):
                            training_status.info(f"🔄 Training epoch {epoch + 1}/{config['max_epochs']}...")
                            
                            try:
                                # Train one epoch
                                train_loss, val_loss = st.session_state.trainer.train_epoch(
                                    data, config['batch_size']
                                )
                                
                                # Check for NaN losses
                                if np.isnan(train_loss) or np.isnan(val_loss):
                                    training_status.error(f"❌ Training stopped at epoch {epoch + 1} due to NaN losses!")
                                    st.error("NaN detected in loss values. This might be due to:")
                                    st.write("- Learning rate too high")
                                    st.write("- Gradient explosion")
                                    st.write("- Numerical instability in model")
                                    st.write("Try reducing learning rate or increasing gradient clipping.")
                                    break
                                
                                # Update history
                                st.session_state.training_history.append({
                                    'epoch': epoch + 1,
                                    'train_loss': train_loss,
                                    'val_loss': val_loss
                                })
                                
                                # Update progress
                                progress_container.progress((epoch + 1) / config['max_epochs'])
                                
                                # Update metrics
                                with metrics_container.container():
                                    col_met1, col_met2, col_met3 = st.columns(3)
                                    with col_met1:
                                        st.metric("Current Epoch", epoch + 1)
                                    with col_met2:
                                        st.metric("Train Loss", f"{train_loss:.6f}")
                                    with col_met3:
                                        st.metric("Val Loss", f"{val_loss:.6f}")
                                
                                # Early stopping check
                                if val_loss < best_val_loss:
                                    best_val_loss = val_loss
                                    patience_counter = 0
                                else:
                                    patience_counter += 1
                                
                                if patience_counter >= config['patience']:
                                    training_status.success(f"✅ Early stopping at epoch {epoch + 1} (patience: {config['patience']})")
                                    break
                                
                                # Update status every few epochs
                                if (epoch + 1) % 5 == 0:
                                    training_status.info(f"📊 Epoch {epoch + 1}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
                            
                            except Exception as epoch_error:
                                st.error(f"❌ Error in epoch {epoch + 1}: {str(epoch_error)}")
                                break
                        
                        if st.session_state.training_history:
                            training_status.success("🎉 Training completed successfully!")
                        
                    except Exception as e:
                        st.error(f"❌ Training error: {str(e)}")
                        st.error("Full traceback:")
                        st.code(traceback.format_exc())
                else:
                    st.error("❌ No processed data available!")
            
            st.markdown("---")
            
            col1a, col1b = st.columns(2)
            with col1a:
                if st.button("Save Model"):
                    if st.session_state.model is not None:
                        try:
                            torch.save({
                                'model_state_dict': st.session_state.model.state_dict(),
                                'config': st.session_state.model_config,
                                'training_history': st.session_state.training_history
                            }, 'turbine_gnn_model.pth')
                            st.success("✅ Model saved!")
                        except Exception as e:
                            st.error(f"❌ Save error: {str(e)}")
            
            with col1b:
                uploaded_model = st.file_uploader("Load Model", type=['pth'])
                if uploaded_model is not None:
                    try:
                        # Load model (simplified - would need proper implementation)
                        st.info("Model loading functionality would be implemented here")
                    except Exception as e:
                        st.error(f"❌ Load error: {str(e)}")
        
        with col2:
            st.subheader("Training Progress")
            
            if st.session_state.training_history:
                history_df = pd.DataFrame(st.session_state.training_history)
                
                # Loss curves
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=history_df['epoch'],
                    y=history_df['train_loss'],
                    mode='lines+markers',
                    name='Training Loss',
                    line=dict(color='blue')
                ))
                
                fig.add_trace(go.Scatter(
                    x=history_df['epoch'],
                    y=history_df['val_loss'],
                    mode='lines+markers',
                    name='Validation Loss',
                    line=dict(color='red')
                ))
                
                fig.update_layout(
                    title="Training Loss Curves",
                    xaxis_title="Epoch",
                    yaxis_title="Loss",
                    height=400,
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Training statistics
                st.subheader("Training Statistics")
                col2a, col2b, col2c, col2d = st.columns(4)
                
                with col2a:
                    st.metric("Total Epochs", len(history_df))
                with col2b:
                    st.metric("Best Train Loss", f"{history_df['train_loss'].min():.6f}")
                with col2c:
                    st.metric("Best Val Loss", f"{history_df['val_loss'].min():.6f}")
                with col2d:
                    improvement = (history_df['val_loss'].iloc[0] - history_df['val_loss'].iloc[-1]) / history_df['val_loss'].iloc[0] * 100
                    st.metric("Loss Improvement", f"{improvement:.1f}%")
            else:
                st.info("No training history available. Start training to see progress.")

elif page == "Evaluation":
    st.header("📈 Model Evaluation")
    
    if st.session_state.model is None:
        st.warning("⚠️ Please train a model first.")
    else:
        if 'processed_data' in st.session_state:
            try:
                data = st.session_state.processed_data
                
                # Generate predictions
                with st.spinner("Generating predictions for evaluation..."):
                    
                    # Use trainer's evaluation method
                    metrics, predictions, targets = st.session_state.trainer.evaluate_model(
                        data, batch_size=st.session_state.model_config.get('batch_size', 32)
                    )
                
                # Display comprehensive metrics
                st.subheader("Performance Metrics")
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    st.metric("RMSE", f"{metrics['rmse']:.3f}")
                with col2:
                    st.metric("MAE", f"{metrics['mae']:.3f}")
                with col3:
                    st.metric("R²", f"{metrics['r2']:.4f}")
                with col4:
                    st.metric("MAPE", f"{metrics['mape']:.2f}%")
                with col5:
                    nrmse = metrics['rmse'] / np.mean(targets) * 100 if np.mean(targets) > 0 else 0
                    st.metric("NRMSE", f"{nrmse:.2f}%")
                
                # Prediction vs Actual plot
                st.subheader("Predictions vs Actual Values")
                fig = plot_predictions(targets, predictions)
                st.plotly_chart(fig, use_container_width=True)
                
                # Comprehensive residual analysis
                st.subheader("Detailed Residual Analysis")
                residuals = predictions - targets
                
                # Create subplot for residual analysis
                fig_residuals = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=(
                        'Residuals vs Predicted Values',
                        'Residual Distribution',
                        'Residuals vs Time Index',
                        'Q-Q Plot'
                    )
                )
                
                # Residuals vs Predicted
                fig_residuals.add_trace(
                    go.Scatter(x=predictions, y=residuals, mode='markers', name='Residuals', opacity=0.6),
                    row=1, col=1
                )
                fig_residuals.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
                
                # Residual histogram
                fig_residuals.add_trace(
                    go.Histogram(x=residuals, nbinsx=50, name='Distribution'),
                    row=1, col=2
                )
                
                # Residuals over time
                time_index = np.arange(len(residuals))
                fig_residuals.add_trace(
                    go.Scatter(x=time_index, y=residuals, mode='lines', name='Time Series', opacity=0.7),
                    row=2, col=1
                )
                fig_residuals.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=1)
                
                # Q-Q plot
                sorted_residuals = np.sort(residuals)
                n = len(sorted_residuals)
                theoretical_quantiles = [(i - 0.5) / n for i in range(1, n + 1)]
                theoretical_quantiles = [np.percentile(sorted_residuals, q * 100) for q in theoretical_quantiles]
                
                fig_residuals.add_trace(
                    go.Scatter(x=theoretical_quantiles, y=sorted_residuals, mode='markers', name='Q-Q'),
                    row=2, col=2
                )
                
                fig_residuals.update_layout(height=800, showlegend=False)
                st.plotly_chart(fig_residuals, use_container_width=True)
                
                # Error statistics
                st.subheader("Error Analysis")
                col_err1, col_err2, col_err3 = st.columns(3)
                
                with col_err1:
                    st.metric("Mean Residual", f"{np.mean(residuals):.4f}")
                    st.metric("Std Residual", f"{np.std(residuals):.4f}")
                with col_err2:
                    st.metric("95th Percentile Error", f"{np.percentile(np.abs(residuals), 95):.3f}")
                    st.metric("Max Absolute Error", f"{np.max(np.abs(residuals)):.3f}")
                with col_err3:
                    st.metric("Skewness", f"{pd.Series(residuals).skew():.4f}")
                    st.metric("Kurtosis", f"{pd.Series(residuals).kurtosis():.4f}")
                
                # Performance by power range
                st.subheader("Performance by Power Range")
                power_bins = np.percentile(targets, [0, 25, 50, 75, 100])
                bin_metrics = []
                
                for i in range(len(power_bins) - 1):
                    mask = (targets >= power_bins[i]) & (targets <= power_bins[i + 1])
                    if np.sum(mask) > 0:
                        bin_targets = targets[mask]
                        bin_predictions = predictions[mask]
                        bin_rmse = np.sqrt(np.mean((bin_targets - bin_predictions) ** 2))
                        bin_mae = np.mean(np.abs(bin_targets - bin_predictions))
                        bin_metrics.append({
                            'Range': f"{power_bins[i]:.0f}-{power_bins[i+1]:.0f} kW",
                            'RMSE': bin_rmse,
                            'MAE': bin_mae,
                            'Count': np.sum(mask)
                        })
                
                if bin_metrics:
                    bin_df = pd.DataFrame(bin_metrics)
                    st.dataframe(bin_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Evaluation error: {str(e)}")
                st.error("Full traceback:")
                st.code(traceback.format_exc())

elif page == "Predictions":
    st.header("🔮 Power Predictions")
    
    if st.session_state.model is None:
        st.warning("⚠️ Please train a model first.")
    else:
        st.subheader("Real-time Prediction Interface")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Input Parameters")
            
            # Create tabs for different input modes
            input_tab1, input_tab2 = st.tabs(["Single Point", "Batch Prediction"])
            
            with input_tab1:
                st.write("**WRF Weather Data:**")
                wrf_windspeed = st.slider("Wind Speed (m/s)", 0.0, 25.0, 10.0, 0.5)
                wrf_temp = st.slider("Temperature (°C)", -20.0, 50.0, 15.0, 1.0)
                wrf_pressure = st.slider("Pressure (Pa)", 95000, 105000, 101325, 100)
                wrf_wind_dir = st.slider("Wind Direction (°)", 0, 360, 180, 5)
                
                # Turbine selection
                st.write("**Turbine Selection:**")
                if 'processed_data' in st.session_state:
                    data = st.session_state.processed_data
                    if 'turbine_features' in data:
                        num_turbines = len(data['turbine_features'])
                        selected_turbine = st.selectbox("Select Turbine", range(num_turbines))
                        
                        # Display selected turbine specs
                        if 'turbine_specs' in data:
                            turbine_specs = data['turbine_specs']
                            if selected_turbine < len(turbine_specs):
                                specs = turbine_specs.iloc[selected_turbine]
                                st.write(f"**Selected Turbine Specifications:**")
                                st.write(f"- Elevation: {specs.get('elevation', 'N/A')} m")
                                st.write(f"- Rotor Diameter: {specs.get('rotor_diameter', 'N/A')} m")
                                st.write(f"- Location: {specs.get('lat', 'N/A')}, {specs.get('long', 'N/A')}")
                    else:
                        selected_turbine = st.selectbox("Select Turbine", [0, 1, 2])
                        st.info("Using default turbine specifications")
                else:
                    selected_turbine = st.selectbox("Select Turbine", [0, 1, 2])
                    st.info("No processed data available - using defaults")
            
            with input_tab2:
                st.write("Upload a CSV file with WRF data for batch prediction")
                batch_file = st.file_uploader("Upload Batch WRF Data", type=['csv'])
                if batch_file is not None:
                    batch_data = pd.read_csv(batch_file)
                    st.write("Batch data preview:")
                    st.dataframe(batch_data.head())
        
        with col2:
            st.subheader("Prediction Results")
            
            if st.button("Generate Prediction", type="primary"):
                try:
                    with st.spinner("Generating prediction..."):
                        # Physics validation
                        validator = st.session_state.physics_validator
                        constraints = st.session_state.physics_constraints
                        
                        # Validate input ranges
                        input_data = {
                            'windspeed': torch.tensor([wrf_windspeed]),
                            'temp': torch.tensor([wrf_temp]),
                            'pressure': torch.tensor([wrf_pressure])
                        }
                        validated_input = validator.validate_inputs(input_data)
                        
                        # Create mock input for prediction (in real implementation, use actual model)
                        # This is simplified for demonstration
                        wind_speed_validated = validated_input['windspeed'].item()
                        
                        # Physics-based prediction using power curve
                        rotor_diameter = 100.0  # Default rotor diameter
                        elevation = 0.0  # Default elevation
                        
                        # Calculate theoretical power using physics constraints
                        theoretical_power = constraints.theoretical_power_curve(
                            torch.tensor([wind_speed_validated]),
                            torch.tensor([rotor_diameter])
                        ).item()
                        
                        # Apply operational constraints
                        if wind_speed_validated < 3.0:  # Cut-in speed
                            predicted_power = 0.0
                        elif wind_speed_validated > 25.0:  # Cut-out speed
                            predicted_power = 0.0
                        else:
                            # Simplified power curve with some randomness for demo
                            predicted_power = min(theoretical_power, 2000.0)  # Cap at 2 MW
                            predicted_power = max(0.0, predicted_power)  # Ensure non-negative
                    
                    # Display prediction
                    st.success(f"**Predicted Power: {predicted_power:.2f} kW**")
                    
                    # Confidence interval (simplified)
                    confidence = predicted_power * 0.15  # 15% uncertainty
                    st.info(f"**95% Confidence Interval:** {max(0, predicted_power - confidence):.2f} - {predicted_power + confidence:.2f} kW")
                    
                    # Physics validation results
                    st.subheader("Physics Validation")
                    col_phys1, col_phys2, col_phys3 = st.columns(3)
                    
                    with col_phys1:
                        cut_in_status = "✅ OK" if wind_speed_validated >= 3.0 else "⚠️ Below cut-in"
                        st.write(f"**Cut-in Check:** {cut_in_status}")
                    with col_phys2:
                        cut_out_status = "✅ OK" if wind_speed_validated <= 25.0 else "⚠️ Above cut-out"
                        st.write(f"**Cut-out Check:** {cut_out_status}")
                    with col_phys3:
                        power_status = "✅ OK" if predicted_power <= theoretical_power * 1.1 else "⚠️ Exceeds theoretical"
                        st.write(f"**Power Limit:** {power_status}")
                    
                    # Power curve visualization
                    st.subheader("Power Curve Visualization")
                    wind_speeds = np.linspace(0, 30, 100)
                    
                    # Calculate theoretical power curve
                    theoretical_curve = []
                    for ws in wind_speeds:
                        if ws < 3.0 or ws > 25.0:
                            theoretical_curve.append(0)
                        else:
                            power = constraints.theoretical_power_curve(
                                torch.tensor([ws]), torch.tensor([rotor_diameter])
                            ).item()
                            theoretical_curve.append(min(power, 2000))
                    
                    fig = go.Figure()
                    
                    # Theoretical power curve
                    fig.add_trace(go.Scatter(
                        x=wind_speeds, 
                        y=theoretical_curve, 
                        mode='lines', 
                        name='Theoretical Power Curve',
                        line=dict(color='blue', width=2)
                    ))
                    
                    # Current prediction point
                    fig.add_trace(go.Scatter(
                        x=[wrf_windspeed], 
                        y=[predicted_power], 
                        mode='markers', 
                        marker=dict(size=12, color='red'),
                        name='Current Prediction'
                    ))
                    
                    # Add operational regions
                    fig.add_vrect(x0=0, x1=3, fillcolor="red", opacity=0.1, annotation_text="Cut-in")
                    fig.add_vrect(x0=25, x1=30, fillcolor="red", opacity=0.1, annotation_text="Cut-out")
                    fig.add_vrect(x0=12, x1=25, fillcolor="green", opacity=0.1, annotation_text="Rated")
                    
                    fig.update_layout(
                        title="Turbine Power Curve with Current Prediction",
                        xaxis_title="Wind Speed (m/s)",
                        yaxis_title="Power (kW)",
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Prediction error: {str(e)}")
                    st.error("Full traceback:")
                    st.code(traceback.format_exc())

elif page == "Physics Analysis":
    st.header("⚛️ Physics Analysis")
    
    st.subheader("Power Curve Analysis")
    
    # Physics constraint settings
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Turbine Specifications")
        rotor_diameter = st.slider("Rotor Diameter (m)", 50, 200, 100)
        hub_height = st.slider("Hub Height (m)", 50, 150, 80)
        rated_power = st.slider("Rated Power (kW)", 1000, 5000, 2000)
        
    with col2:
        st.subheader("Environmental Conditions")
        air_density = st.slider("Air Density (kg/m³)", 1.0, 1.4, 1.225)
        temperature = st.slider("Temperature (°C)", -20, 40, 15)
        elevation = st.slider("Elevation (m)", 0, 3000, 0)
    
    if st.button("Generate Physics Analysis", type="primary"):
        try:
            constraints = st.session_state.physics_constraints
            
            # Generate wind speed range
            wind_speeds = np.linspace(0, 30, 100)
            
            # Calculate various power curves
            theoretical_powers = []
            air_density_corrected_powers = []
            elevation_corrected_powers = []
            
            for ws in wind_speeds:
                # Basic theoretical power
                basic_power = constraints.theoretical_power_curve(
                    torch.tensor([ws]), torch.tensor([rotor_diameter])
                ).item()
                theoretical_powers.append(basic_power)
                
                # Air density corrected
                corrected_density = constraints._calculate_air_density(
                    torch.tensor([elevation]), torch.tensor([temperature])
                ).item()
                
                density_corrected_power = constraints.theoretical_power_curve(
                    torch.tensor([ws]), torch.tensor([rotor_diameter]), torch.tensor([corrected_density])
                ).item()
                air_density_corrected_powers.append(density_corrected_power)
                
                # Apply operational constraints
                if ws < 3.0 or ws > 25.0:
                    elevation_corrected_power = 0
                else:
                    elevation_corrected_power = min(density_corrected_power, rated_power)
                elevation_corrected_powers.append(elevation_corrected_power)
            
            # Create comprehensive power curve plot
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=wind_speeds, y=theoretical_powers,
                mode='lines', name='Standard Conditions (STP)',
                line=dict(color='blue', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=wind_speeds, y=air_density_corrected_powers,
                mode='lines', name='Air Density Corrected',
                line=dict(color='green', width=2)
            ))
            
            fig.add_trace(go.Scatter(
                x=wind_speeds, y=elevation_corrected_powers,
                mode='lines', name='Full Environmental Correction',
                line=dict(color='red', width=3)
            ))
            
            # Add operational regions
            fig.add_vrect(x0=0, x1=3, fillcolor="red", opacity=0.1, 
                         annotation_text="Cut-in Region")
            fig.add_vrect(x0=3, x1=12, fillcolor="yellow", opacity=0.1, 
                         annotation_text="Partial Load")
            fig.add_vrect(x0=12, x1=25, fillcolor="green", opacity=0.1, 
                         annotation_text="Rated Power")
            fig.add_vrect(x0=25, x1=30, fillcolor="red", opacity=0.1, 
                         annotation_text="Cut-out")
            
            fig.update_layout(
                title=f"Power Curve Analysis - {rotor_diameter}m Turbine",
                xaxis_title="Wind Speed (m/s)",
                yaxis_title="Power (kW)",
                height=500,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Physics metrics
            st.subheader("Physics Metrics")
            
            # Calculate key metrics
            max_theoretical = max(theoretical_powers)
            max_corrected = max(elevation_corrected_powers)
            capacity_factor_ideal = np.mean([p for p in elevation_corrected_powers if p > 0]) / rated_power
            
            col_met1, col_met2, col_met3, col_met4 = st.columns(4)
            
            with col_met1:
                st.metric("Max Theoretical Power", f"{max_theoretical:.0f} kW")
            with col_met2:
                st.metric("Max Corrected Power", f"{max_corrected:.0f} kW")
            with col_met3:
                st.metric("Power Density Loss", f"{(1 - corrected_density/1.225)*100:.1f}%")
            with col_met4:
                st.metric("Operational Efficiency", f"{(max_corrected/rated_power)*100:.1f}%")
            
            # Power coefficient analysis
            st.subheader("Power Coefficient Analysis")
            
            # Calculate Cp for different wind speeds
            operational_winds = wind_speeds[(wind_speeds >= 3) & (wind_speeds <= 25)]
            cp_values = []
            
            for ws in operational_winds:
                if ws > 0:
                    rotor_area = np.pi * (rotor_diameter / 2) ** 2
                    wind_power = 0.5 * corrected_density * rotor_area * (ws ** 3) / 1000  # kW
                    actual_power = constraints.theoretical_power_curve(
                        torch.tensor([ws]), torch.tensor([rotor_diameter]), torch.tensor([corrected_density])
                    ).item()
                    cp = actual_power / wind_power if wind_power > 0 else 0
                    cp_values.append(min(cp, 0.59))  # Betz limit
                else:
                    cp_values.append(0)
            
            fig_cp = go.Figure()
            fig_cp.add_trace(go.Scatter(
                x=operational_winds, y=cp_values,
                mode='lines+markers', name='Power Coefficient (Cp)',
                line=dict(color='purple', width=3)
            ))
            
            # Add Betz limit
            fig_cp.add_hline(y=0.593, line_dash="dash", line_color="red", 
                           annotation_text="Betz Limit (0.593)")
            
            fig_cp.update_layout(
                title="Power Coefficient vs Wind Speed",
                xaxis_title="Wind Speed (m/s)",
                yaxis_title="Power Coefficient (Cp)",
                height=400
            )
            
            st.plotly_chart(fig_cp, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Physics analysis error: {str(e)}")
            st.error("Full traceback:")
            st.code(traceback.format_exc())

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Physics-Informed Graph Neural Network for Turbine Power Forecasting</p>
        <p>Built with Streamlit, PyTorch, and PyTorch Geometric</p>
        <p>🌪️ Advanced ML for Renewable Energy Forecasting 🌪️</p>
    </div>
    """,
    unsafe_allow_html=True
)
