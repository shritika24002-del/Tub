import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Dict, List, Tuple, Optional
import warnings
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)

class TurbineDataLoader:
    """
    Robust data loader for WRF, SCADA, turbine specifications, and power curve data.
    Handles temporal alignment, missing data, and proper data structuring for GNN training.
    """
    
    def __init__(self):
        self.wrf_scaler = RobustScaler()  # More robust to outliers
        self.scada_scaler = RobustScaler()
        self.target_scaler = MinMaxScaler(feature_range=(0.01, 0.99))  # Avoid exact 0/1
        self.fitted = False
        self.logger = logging.getLogger(__name__)
    
    def load_wrf_data(self, wrf_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load and validate WRF weather data with robust error handling.
        """
        required_cols = ['timestamp', 'turbine_id', 'wrf_windspeed', 'wrf_temp', 'wrf_pressure', 'wrf_wind_dir']
        
        # Validate columns
        missing_cols = [col for col in required_cols if col not in wrf_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required WRF columns: {missing_cols}")
        
        wrf_clean = wrf_df.copy()
        
        # Convert timestamp with error handling
        try:
            wrf_clean['timestamp'] = pd.to_datetime(wrf_clean['timestamp'], errors='coerce')
            # Remove rows with invalid timestamps
            wrf_clean = wrf_clean.dropna(subset=['timestamp'])
        except Exception as e:
            self.logger.error(f"Error parsing timestamps: {e}")
            raise
        
        # Sort by timestamp and turbine_id
        wrf_clean = wrf_clean.sort_values(['timestamp', 'turbine_id']).reset_index(drop=True)
        
        # Robust data validation with percentile-based clipping
        numeric_columns = ['wrf_windspeed', 'wrf_temp', 'wrf_pressure', 'wrf_wind_dir']
        
        for col in numeric_columns:
            if col in wrf_clean.columns:
                # Remove extreme outliers (beyond 5th and 95th percentiles with safety margins)
                if col == 'wrf_windspeed':
                    # Wind speed should be between 0 and reasonable max (50 m/s)
                    wrf_clean[col] = np.clip(wrf_clean[col], 0, 50)
                elif col == 'wrf_temp':
                    # Temperature reasonable range
                    wrf_clean[col] = np.clip(wrf_clean[col], -50, 60)
                elif col == 'wrf_pressure':
                    # Atmospheric pressure reasonable range
                    wrf_clean[col] = np.clip(wrf_clean[col], 80000, 110000)
                elif col == 'wrf_wind_dir':
                    # Wind direction normalization
                    wrf_clean[col] = wrf_clean[col] % 360
                
                # Additional NaN handling
                wrf_clean[col] = wrf_clean[col].replace([np.inf, -np.inf], np.nan)
        
        # Log data quality
        total_rows = len(wrf_clean)
        for col in numeric_columns:
            nan_count = wrf_clean[col].isna().sum()
            self.logger.info(f"WRF {col}: {nan_count}/{total_rows} ({nan_count/total_rows*100:.2f}%) NaN values")
        
        return wrf_clean
    
    def load_scada_data(self, scada_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load and validate SCADA operational data with robust outlier removal.
        """
        required_cols = ['timestamp', 'turbine_id', 'scada_power', 'scada_windspeed', 'scada_temp', 'scada_wind_dir']
        
        # Validate columns
        missing_cols = [col for col in required_cols if col not in scada_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required SCADA columns: {missing_cols}")
        
        scada_clean = scada_df.copy()
        
        # Convert timestamp
        try:
            scada_clean['timestamp'] = pd.to_datetime(scada_clean['timestamp'], errors='coerce')
            scada_clean = scada_clean.dropna(subset=['timestamp'])
        except Exception as e:
            self.logger.error(f"Error parsing SCADA timestamps: {e}")
            raise
        
        # Sort by timestamp and turbine_id
        scada_clean = scada_clean.sort_values(['timestamp', 'turbine_id']).reset_index(drop=True)
        
        # Robust outlier removal for power data
        if 'scada_power' in scada_clean.columns:
            # Remove negative power values (except small negatives which might be valid)
            scada_clean.loc[scada_clean['scada_power'] < -50, 'scada_power'] = np.nan
            
            # Cap extremely high values
            scada_clean['scada_power'] = np.clip(scada_clean['scada_power'], -50, 10000)
            
            # Robust outlier detection per turbine using IQR
            for turbine_id in scada_clean['turbine_id'].unique():
                turbine_mask = scada_clean['turbine_id'] == turbine_id
                power_values = scada_clean.loc[turbine_mask, 'scada_power']
                
                if len(power_values) > 10:  # Enough data for meaningful statistics
                    Q1 = power_values.quantile(0.25)
                    Q3 = power_values.quantile(0.75)
                    IQR = Q3 - Q1
                    
                    if IQR > 0:  # Avoid division by zero
                        lower_bound = Q1 - 2.5 * IQR  # More conservative bounds
                        upper_bound = Q3 + 2.5 * IQR
                        
                        outlier_mask = (power_values < lower_bound) | (power_values > upper_bound)
                        outlier_indices = scada_clean.index[turbine_mask][outlier_mask]
                        scada_clean.loc[outlier_indices, 'scada_power'] = np.nan
        
        # Validate other numeric columns
        numeric_columns = ['scada_windspeed', 'scada_temp', 'scada_wind_dir']
        for col in numeric_columns:
            if col in scada_clean.columns:
                # Apply similar validation as WRF data
                if 'windspeed' in col:
                    scada_clean[col] = np.clip(scada_clean[col], 0, 50)
                elif 'temp' in col:
                    scada_clean[col] = np.clip(scada_clean[col], -50, 60)
                elif 'wind_dir' in col:
                    scada_clean[col] = scada_clean[col] % 360
                
                scada_clean[col] = scada_clean[col].replace([np.inf, -np.inf], np.nan)
        
        return scada_clean
    
    def load_turbine_specs(self, turbine_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load and validate turbine specifications.
        """
        required_cols = ['turbine_id', 'elevation', 'rotor_diameter', 'lat', 'long', 'turbine_model']
        
        # Validate columns
        missing_cols = [col for col in required_cols if col not in turbine_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required turbine spec columns: {missing_cols}")
        
        turbine_clean = turbine_df.copy()
        
        # Data validation with more realistic bounds
        turbine_clean['elevation'] = np.clip(turbine_clean['elevation'], -500, 5000)
        turbine_clean['rotor_diameter'] = np.clip(turbine_clean['rotor_diameter'], 20, 250)
        turbine_clean['lat'] = np.clip(turbine_clean['lat'], -90, 90)
        turbine_clean['long'] = np.clip(turbine_clean['long'], -180, 180)
        
        # Remove any completely invalid rows
        numeric_cols = ['elevation', 'rotor_diameter', 'lat', 'long']
        turbine_clean = turbine_clean.dropna(subset=numeric_cols)
        
        return turbine_clean
    
    def load_power_curve_data(self, power_curve_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load and validate power curve data with interpolation for missing points.
        """
        required_cols = ['turbine_model', 'wind_speed', 'power_output']
        
        # Validate columns
        missing_cols = [col for col in required_cols if col not in power_curve_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required power curve columns: {missing_cols}")
        
        power_curve_clean = power_curve_df.copy()
        
        # Sort by turbine model and wind speed
        power_curve_clean = power_curve_clean.sort_values(['turbine_model', 'wind_speed']).reset_index(drop=True)
        
        # Data validation
        power_curve_clean['wind_speed'] = np.clip(power_curve_clean['wind_speed'], 0, 50)
        power_curve_clean['power_output'] = np.clip(power_curve_clean['power_output'], 0, 15000)  # Up to 15MW
        
        # Fill missing power curve points for each turbine model
        for model in power_curve_clean['turbine_model'].unique():
            model_mask = power_curve_clean['turbine_model'] == model
            model_data = power_curve_clean[model_mask].copy()
            
            if len(model_data) > 3:  # Need minimum points for interpolation
                # Interpolate missing wind speed points
                wind_speeds = np.arange(0, 26, 0.5)  # 0.5 m/s resolution
                power_interp = np.interp(wind_speeds, model_data['wind_speed'], model_data['power_output'])
                
                # Create complete power curve
                complete_curve = pd.DataFrame({
                    'turbine_model': model,
                    'wind_speed': wind_speeds,
                    'power_output': power_interp
                })
                
                # Replace original data with complete curve
                power_curve_clean = power_curve_clean[~model_mask]
                power_curve_clean = pd.concat([power_curve_clean, complete_curve], ignore_index=True)
        
        return power_curve_clean
    
    def align_temporal_data(self, wrf_df: pd.DataFrame, scada_df: pd.DataFrame, 
                           time_window: int = 15) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Align WRF and SCADA data temporally with robust timestamp handling.
        """
        # Create copy to avoid modifying original data
        wrf_aligned = wrf_df.copy()
        scada_aligned = scada_df.copy()
        
        # Round timestamps to nearest time window
        try:
            wrf_aligned['timestamp_rounded'] = wrf_aligned['timestamp'].dt.round(f'{time_window}min')
            scada_aligned['timestamp_rounded'] = scada_aligned['timestamp'].dt.round(f'{time_window}min')
        except Exception as e:
            self.logger.error(f"Error rounding timestamps: {e}")
            raise
        
        # Find common time range with buffer
        wrf_start = wrf_aligned['timestamp_rounded'].min()
        wrf_end = wrf_aligned['timestamp_rounded'].max()
        scada_start = scada_aligned['timestamp_rounded'].min()
        scada_end = scada_aligned['timestamp_rounded'].max()
        
        common_start = max(wrf_start, scada_start)
        common_end = min(wrf_end, scada_end)
        
        self.logger.info(f"Common time range: {common_start} to {common_end}")
        
        # Filter to common time range
        wrf_aligned = wrf_aligned[
            (wrf_aligned['timestamp_rounded'] >= common_start) & 
            (wrf_aligned['timestamp_rounded'] <= common_end)
        ].copy()
        
        scada_aligned = scada_aligned[
            (scada_aligned['timestamp_rounded'] >= common_start) & 
            (scada_aligned['timestamp_rounded'] <= common_end)
        ].copy()
        
        # Remove duplicates (keep first occurrence)
        wrf_aligned = wrf_aligned.drop_duplicates(subset=['turbine_id', 'timestamp_rounded'], keep='first')
        scada_aligned = scada_aligned.drop_duplicates(subset=['turbine_id', 'timestamp_rounded'], keep='first')
        
        # Create complete time series grid for each turbine
        wrf_aligned = self._create_complete_time_grid(wrf_aligned, time_window)
        scada_aligned = self._create_complete_time_grid(scada_aligned, time_window)
        
        return wrf_aligned, scada_aligned
    
    def _create_complete_time_grid(self, df: pd.DataFrame, time_window: int) -> pd.DataFrame:
        """
        Create a complete time grid for each turbine to handle missing timestamps.
        """
        if df.empty:
            return df
        
        # Get unique turbines and time range
        unique_turbines = df['turbine_id'].unique()
        time_start = df['timestamp_rounded'].min()
        time_end = df['timestamp_rounded'].max()
        
        # Create complete time series
        complete_time_range = pd.date_range(start=time_start, end=time_end, freq=f'{time_window}min')
        
        # Create complete grid
        complete_grids = []
        for turbine_id in unique_turbines:
            turbine_grid = pd.DataFrame({
                'turbine_id': turbine_id,
                'timestamp_rounded': complete_time_range
            })
            complete_grids.append(turbine_grid)
        
        complete_df = pd.concat(complete_grids, ignore_index=True)
        
        # Merge with original data
        merged_df = complete_df.merge(df, on=['turbine_id', 'timestamp_rounded'], how='left')
        
        return merged_df
    
    def handle_missing_data(self, df: pd.DataFrame, method: str = 'interpolate', 
                          max_gap_hours: int = 6) -> pd.DataFrame:
        """
        Handle missing data with gap-aware interpolation.
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df_clean = df.copy()
        
        # Remove columns that are mostly NaN (>70%)
        cols_to_remove = []
        for col in numeric_cols:
            nan_percentage = df[col].isnull().sum() / len(df)
            if nan_percentage > 0.7:
                self.logger.warning(f"Column {col} has {nan_percentage*100:.1f}% missing values, removing it.")
                cols_to_remove.append(col)
        
        if cols_to_remove:
            df_clean = df_clean.drop(columns=cols_to_remove)
            numeric_cols = [col for col in numeric_cols if col not in cols_to_remove]
        
        if not numeric_cols:
            self.logger.warning("No valid numeric columns remaining after NaN filtering")
            return df_clean
        
        # Gap-aware interpolation by turbine
        for turbine_id in df_clean['turbine_id'].unique():
            turbine_mask = df_clean['turbine_id'] == turbine_id
            turbine_data = df_clean.loc[turbine_mask].copy()
            
            if len(turbine_data) == 0:
                continue
            
            for col in numeric_cols:
                if col not in turbine_data.columns:
                    continue
                
                # Identify data gaps
                is_missing = turbine_data[col].isnull()
                
                if method == 'interpolate':
                    # Linear interpolation with gap limit
                    turbine_data[col] = turbine_data[col].interpolate(
                        method='time' if 'timestamp' in turbine_data.columns else 'linear',
                        limit=max_gap_hours * 4,  # Assuming 15-min intervals
                        limit_direction='both'
                    )
                elif method == 'forward_fill':
                    turbine_data[col] = turbine_data[col].fillna(method='ffill', limit=max_gap_hours * 4)
                    turbine_data[col] = turbine_data[col].fillna(method='bfill', limit=max_gap_hours * 4)
                elif method == 'knn':
                    # For KNN, we'll use median as fallback for remaining NaNs
                    median_val = turbine_data[col].median()
                    turbine_data[col] = turbine_data[col].fillna(median_val)
            
            # Update the main dataframe
            df_clean.loc[turbine_mask, numeric_cols] = turbine_data[numeric_cols]
        
        # Final cleanup: fill remaining NaNs with column medians
        for col in numeric_cols:
            if col in df_clean.columns and df_clean[col].isnull().any():
                median_val = df_clean[col].median()
                if not np.isnan(median_val):
                    df_clean[col] = df_clean[col].fillna(median_val)
                else:
                    # If median is NaN, use a reasonable default
                    if 'power' in col.lower():
                        df_clean[col] = df_clean[col].fillna(0)
                    elif 'temp' in col.lower():
                        df_clean[col] = df_clean[col].fillna(15)  # 15°C default
                    elif 'windspeed' in col.lower():
                        df_clean[col] = df_clean[col].fillna(7)   # 7 m/s default
                    elif 'pressure' in col.lower():
                        df_clean[col] = df_clean[col].fillna(101325)  # Standard pressure
                    else:
                        df_clean[col] = df_clean[col].fillna(0)
        
        return df_clean


class TurbineDataset(Dataset):
    """
    Robust PyTorch Dataset for turbine power forecasting.
    """
    
    def __init__(self, wrf_features: np.ndarray, scada_features: Optional[np.ndarray],
                 turbine_features: np.ndarray, targets: Optional[np.ndarray],
                 edge_index: torch.Tensor, turbine_ids: List[int],
                 feature_mask: Optional[np.ndarray] = None):
        
        # Convert to tensors with proper error handling
        try:
            self.wrf_features = torch.FloatTensor(np.nan_to_num(wrf_features, nan=0.0))
        except Exception as e:
            raise ValueError(f"Error converting WRF features to tensor: {e}")
        
        if scada_features is not None:
            try:
                self.scada_features = torch.FloatTensor(np.nan_to_num(scada_features, nan=0.0))
            except Exception as e:
                raise ValueError(f"Error converting SCADA features to tensor: {e}")
        else:
            self.scada_features = None
        
        try:
            self.turbine_features = torch.FloatTensor(np.nan_to_num(turbine_features, nan=0.0))
        except Exception as e:
            raise ValueError(f"Error converting turbine features to tensor: {e}")
        
        if targets is not None:
            try:
                self.targets = torch.FloatTensor(np.nan_to_num(targets, nan=0.0))
            except Exception as e:
                raise ValueError(f"Error converting targets to tensor: {e}")
        else:
            self.targets = None
        
        self.edge_index = edge_index
        self.turbine_ids = turbine_ids
        self.feature_mask = feature_mask
        
        # Validate tensor shapes
        self._validate_tensors()
        
    def _validate_tensors(self):
        """Validate tensor shapes and detect potential issues."""
        if len(self.wrf_features) != len(self.turbine_features):
            raise ValueError(f"WRF features length {len(self.wrf_features)} != turbine features length {len(self.turbine_features)}")
        
        if self.targets is not None and len(self.targets) != len(self.wrf_features):
            raise ValueError(f"Targets length {len(self.targets)} != features length {len(self.wrf_features)}")
        
        if self.scada_features is not None and len(self.scada_features) != len(self.wrf_features):
            raise ValueError(f"SCADA features length {len(self.scada_features)} != WRF features length {len(self.wrf_features)}")
        
        # Check for inf values
        if torch.isinf(self.wrf_features).any():
            raise ValueError("Infinite values detected in WRF features")
        
        if torch.isinf(self.turbine_features).any():
            raise ValueError("Infinite values detected in turbine features")
        
        if self.targets is not None and torch.isinf(self.targets).any():
            raise ValueError("Infinite values detected in targets")
        
    def __len__(self):
        return len(self.targets) if self.targets is not None else len(self.wrf_features)
    
    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self)}")
        
        batch_data = {
            'wrf_features': self.wrf_features[idx],
            'turbine_features': self.turbine_features[idx],
            'edge_index': self.edge_index,
            'turbine_id': self.turbine_ids[idx] if idx < len(self.turbine_ids) else 0
        }
        
        if self.targets is not None:
            batch_data['targets'] = self.targets[idx]
        
        if self.scada_features is not None:
            batch_data['scada_features'] = self.scada_features[idx]
        
        if self.feature_mask is not None:
            batch_data['feature_mask'] = self.feature_mask[idx]
        
        return batch_data


def create_spatial_graph(turbine_specs: pd.DataFrame, max_distance: float = 10.0,
                        min_connections: int = 1) -> torch.Tensor:
    """
    Create spatial graph based on turbine locations with improved connectivity.
    """
    from math import radians, cos, sin, asin, sqrt
    
    def haversine(lon1, lat1, lon2, lat2):
        """Calculate great circle distance between two points."""
        try:
            lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
            dlon = lon2 - lon1
            dlat = lat2 - lat1
            a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
            c = 2 * asin(sqrt(max(0, min(1, a))))  # Clamp to [0,1] for numerical stability
            r = 6371  # Radius of earth in kilometers
            return c * r
        except (ValueError, ZeroDivisionError):
            return float('inf')
    
    turbine_coords = turbine_specs[['turbine_id', 'lat', 'long']].values
    num_turbines = len(turbine_coords)
    
    # Calculate distance matrix
    distances = np.full((num_turbines, num_turbines), np.inf)
    
    for i, (id1, lat1, lon1) in enumerate(turbine_coords):
        for j, (id2, lat2, lon2) in enumerate(turbine_coords):
            if i != j:
                distances[i, j] = haversine(lon1, lat1, lon2, lat2)
            else:
                distances[i, j] = 0
    
    # Create edges based on distance
    edges = []
    
    for i in range(num_turbines):
        # Find neighbors within max_distance
        neighbors = np.where((distances[i] <= max_distance) & (distances[i] > 0))[0]
        
        # If no neighbors within max_distance, connect to closest turbines
        if len(neighbors) < min_connections:
            # Get k closest turbines (excluding self)
            k = min(min_connections, num_turbines - 1)
            if k > 0:
                closest_indices = np.argsort(distances[i])[1:k+1]  # Exclude self (distance=0)
                neighbors = closest_indices
        
        # Add edges
        for j in neighbors:
            edges.append([i, j])
    
    # Ensure minimum connectivity by adding self-loops if no edges
    if not edges:
        edges = [[i, i] for i in range(num_turbines)]
    
    # Convert to tensor
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    # Ensure edge_index has correct shape
    if edge_index.numel() == 0:
        # Create self-loops as fallback
        edge_index = torch.stack([torch.arange(num_turbines), torch.arange(num_turbines)])
    
    return edge_index
