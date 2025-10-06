import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import KNNImputer
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class TurbineDataPreprocessor:
    """
    Comprehensive preprocessing pipeline for turbine power forecasting data.
    Handles NaN values, outliers, normalization, and feature engineering.
    """
    
    def __init__(self):
        self.wrf_scaler = RobustScaler()  # Robust to outliers
        self.scada_scaler = RobustScaler()
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        self.turbine_scaler = StandardScaler()
        self.imputer = KNNImputer(n_neighbors=5)
        self.fitted = False
        self.feature_stats = {}
    
    def detect_outliers(self, df: pd.DataFrame, columns: List[str], method: str = 'iqr') -> pd.DataFrame:
        """
        Detect and handle outliers using IQR or Z-score method.
        """
        df_clean = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap outliers instead of removing them
                df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df_clean = df_clean[z_scores < 3]  # Remove z-score > 3
        
        return df_clean
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'knn') -> pd.DataFrame:
        """
        Handle missing values using various strategies.
        """
        df_clean = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove columns that are mostly NaN (>50%)
        for col in numeric_cols:
            if df[col].isnull().sum() / len(df) > 0.5:
                print(f"Warning: Column {col} has >50% missing values, removing it.")
                df_clean = df_clean.drop(columns=[col])
                numeric_cols.remove(col)
        
        if not numeric_cols:
            raise ValueError("No valid numeric columns remaining after NaN filtering")
        
        if strategy == 'knn':
            # Use KNN imputation
            df_clean[numeric_cols] = self.imputer.fit_transform(df_clean[numeric_cols])
        elif strategy == 'interpolate':
            # Time-based interpolation
            if 'timestamp' in df.columns or 'timestamp_rounded' in df.columns:
                time_col = 'timestamp' if 'timestamp' in df.columns else 'timestamp_rounded'
                df_clean = df_clean.sort_values(time_col)
                df_clean[numeric_cols] = df_clean[numeric_cols].interpolate(method='time')
            else:
                df_clean[numeric_cols] = df_clean[numeric_cols].interpolate(method='linear')
        elif strategy == 'forward_fill':
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(method='ffill')
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(method='bfill')  # Fallback
        
        # Final NaN check - fill remaining with median
        for col in numeric_cols:
            if df_clean[col].isnull().any():
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
        
        return df_clean
    
    def engineer_features(self, wrf_df: pd.DataFrame, scada_df: Optional[pd.DataFrame] = None,
                         turbine_specs: pd.DataFrame = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Engineer additional features for better model performance.
        """
        wrf_enhanced = wrf_df.copy()
        scada_enhanced = scada_df.copy() if scada_df is not None else None
        
        # Time-based features
        if 'timestamp' in wrf_enhanced.columns:
            wrf_enhanced['hour'] = pd.to_datetime(wrf_enhanced['timestamp']).dt.hour
            wrf_enhanced['day_of_week'] = pd.to_datetime(wrf_enhanced['timestamp']).dt.dayofweek
            wrf_enhanced['month'] = pd.to_datetime(wrf_enhanced['timestamp']).dt.month
            wrf_enhanced['season'] = pd.to_datetime(wrf_enhanced['timestamp']).dt.month % 12 // 3 + 1
        
        # Wind-based features
        if all(col in wrf_enhanced.columns for col in ['wrf_windspeed', 'wrf_wind_dir']):
            # Wind components
            wrf_enhanced['wind_u'] = wrf_enhanced['wrf_windspeed'] * np.cos(np.radians(wrf_enhanced['wrf_wind_dir']))
            wrf_enhanced['wind_v'] = wrf_enhanced['wrf_windspeed'] * np.sin(np.radians(wrf_enhanced['wrf_wind_dir']))
            
            # Wind power density (proportional to v^3)
            wrf_enhanced['wind_power_density'] = np.power(wrf_enhanced['wrf_windspeed'], 3)
        
        # Temperature-based features
        if 'wrf_temp' in wrf_enhanced.columns:
            # Air density correction (simplified)
            if 'wrf_pressure' in wrf_enhanced.columns:
                # Air density = P / (R * T), where R = 287 J/(kg*K)
                temp_kelvin = wrf_enhanced['wrf_temp'] + 273.15
                wrf_enhanced['air_density'] = wrf_enhanced['wrf_pressure'] / (287 * temp_kelvin)
            
            # Temperature stability
            wrf_enhanced['temp_stability'] = np.abs(wrf_enhanced['wrf_temp'] - wrf_enhanced['wrf_temp'].rolling(window=4).mean())
        
        # Turbine-specific features
        if turbine_specs is not None:
            turbine_dict = turbine_specs.set_index('turbine_id').to_dict('index')
            
            def add_turbine_features(row):
                turbine_id = row['turbine_id']
                if turbine_id in turbine_dict:
                    specs = turbine_dict[turbine_id]
                    # Height correction for wind speed (power law)
                    if 'elevation' in specs and 'wrf_windspeed' in row:
                        # Assume WRF is at 10m, turbine hub at 80m + elevation
                        hub_height = 80 + specs['elevation']
                        row['corrected_windspeed'] = row['wrf_windspeed'] * ((hub_height / 10) ** 0.143)
                return row
            
            wrf_enhanced = wrf_enhanced.apply(add_turbine_features, axis=1)
        
        # SCADA features (if available during training)
        if scada_enhanced is not None:
            # Power curve efficiency
            if all(col in scada_enhanced.columns for col in ['scada_power', 'scada_windspeed']):
                scada_enhanced['power_efficiency'] = scada_enhanced['scada_power'] / (scada_enhanced['scada_windspeed'] ** 3 + 1e-6)
            
            # Operational status indicators
            if 'scada_power' in scada_enhanced.columns:
                scada_enhanced['is_operational'] = (scada_enhanced['scada_power'] > 0).astype(int)
                scada_enhanced['power_gradient'] = scada_enhanced.groupby('turbine_id')['scada_power'].diff()
        
        return wrf_enhanced, scada_enhanced
    
    def normalize_features(self, wrf_df: pd.DataFrame, scada_df: Optional[pd.DataFrame],
                          turbine_specs: pd.DataFrame, fit: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Normalize features using robust scaling.
        """
        # WRF features
        wrf_feature_cols = [col for col in wrf_df.columns if col not in ['timestamp', 'timestamp_rounded', 'turbine_id']]
        wrf_features = wrf_df[wrf_feature_cols].values
        
        if fit:
            wrf_normalized = self.wrf_scaler.fit_transform(wrf_features)
            self.feature_stats['wrf_columns'] = wrf_feature_cols
        else:
            wrf_normalized = self.wrf_scaler.transform(wrf_features)
        
        # SCADA features (if available)
        scada_normalized = None
        if scada_df is not None:
            scada_feature_cols = [col for col in scada_df.columns 
                                if col not in ['timestamp', 'timestamp_rounded', 'turbine_id', 'scada_power']]
            scada_features = scada_df[scada_feature_cols].values
            
            if fit:
                scada_normalized = self.scada_scaler.fit_transform(scada_features)
                self.feature_stats['scada_columns'] = scada_feature_cols
            else:
                scada_normalized = self.scada_scaler.transform(scada_features)
        
        # Turbine specifications
        turbine_feature_cols = [col for col in turbine_specs.columns if col not in ['turbine_id', 'turbine_model']]
        turbine_features = turbine_specs[turbine_feature_cols].values
        
        if fit:
            turbine_normalized = self.turbine_scaler.fit_transform(turbine_features)
            self.feature_stats['turbine_columns'] = turbine_feature_cols
        else:
            turbine_normalized = self.turbine_scaler.transform(turbine_features)
        
        return wrf_normalized, scada_normalized, turbine_normalized
    
    def normalize_targets(self, targets: np.ndarray, fit: bool = True) -> np.ndarray:
        """
        Normalize target values (power output).
        """
        targets_reshaped = targets.reshape(-1, 1)
        
        if fit:
            targets_normalized = self.target_scaler.fit_transform(targets_reshaped)
        else:
            targets_normalized = self.target_scaler.transform(targets_reshaped)
        
        return targets_normalized.flatten()
    
    def denormalize_targets(self, targets_normalized: np.ndarray) -> np.ndarray:
        """
        Denormalize target predictions back to original scale.
        """
        targets_reshaped = targets_normalized.reshape(-1, 1)
        targets_original = self.target_scaler.inverse_transform(targets_reshaped)
        return targets_original.flatten()
    
    def create_lag_features(self, df: pd.DataFrame, target_col: str, lags: List[int] = [1, 2, 3, 6]) -> pd.DataFrame:
        """
        Create lag features for time series data.
        """
        df_lagged = df.copy()
        
        for lag in lags:
            df_lagged[f'{target_col}_lag_{lag}'] = df_lagged.groupby('turbine_id')[target_col].shift(lag)
        
        # Rolling statistics
        for window in [3, 6, 12]:  # 45min, 1.5hr, 3hr windows
            df_lagged[f'{target_col}_rolling_mean_{window}'] = (
                df_lagged.groupby('turbine_id')[target_col]
                .rolling(window=window, min_periods=1)
                .mean().reset_index(0, drop=True)
            )
            df_lagged[f'{target_col}_rolling_std_{window}'] = (
                df_lagged.groupby('turbine_id')[target_col]
                .rolling(window=window, min_periods=1)
                .std().reset_index(0, drop=True)
            )
        
        return df_lagged
    
    def process_all_data(self, wrf_df: pd.DataFrame, scada_df: pd.DataFrame,
                        turbine_specs: pd.DataFrame, power_curve_df: pd.DataFrame) -> Dict:
        """
        Complete preprocessing pipeline.
        """
        print("Starting data preprocessing...")
        
        # 1. Handle missing values
        print("Handling missing values...")
        wrf_clean = self.handle_missing_values(wrf_df, strategy='knn')
        scada_clean = self.handle_missing_values(scada_df, strategy='knn')
        
        # 2. Detect and handle outliers
        print("Detecting outliers...")
        wrf_cols = ['wrf_windspeed', 'wrf_temp', 'wrf_pressure', 'wrf_wind_dir']
        scada_cols = ['scada_power', 'scada_windspeed', 'scada_temp', 'scada_wind_dir']
        
        wrf_clean = self.detect_outliers(wrf_clean, wrf_cols, method='iqr')
        scada_clean = self.detect_outliers(scada_clean, scada_cols, method='iqr')
        
        # 3. Feature engineering
        print("Engineering features...")
        wrf_enhanced, scada_enhanced = self.engineer_features(wrf_clean, scada_clean, turbine_specs)
        
        # 4. Create lag features for target
        print("Creating lag features...")
        if 'scada_power' in scada_enhanced.columns:
            scada_enhanced = self.create_lag_features(scada_enhanced, 'scada_power')
        
        # 5. Normalize features
        print("Normalizing features...")
        wrf_normalized, scada_normalized, turbine_normalized = self.normalize_features(
            wrf_enhanced, scada_enhanced, turbine_specs, fit=True
        )
        
        # 6. Normalize targets
        targets = None
        if scada_enhanced is not None and 'scada_power' in scada_enhanced.columns:
            targets = scada_enhanced['scada_power'].values
            targets_normalized = self.normalize_targets(targets, fit=True)
        
        # 7. Create spatial graph
        from data_loader import create_spatial_graph
        edge_index = create_spatial_graph(turbine_specs, max_distance=10.0)
        
        self.fitted = True
        
        # Prepare output dictionary
        processed_data = {
            'wrf_features': wrf_normalized,
            'scada_features': scada_normalized,
            'turbine_features': turbine_normalized,
            'targets': targets_normalized if targets is not None else None,
            'edge_index': edge_index,
            'turbine_specs': turbine_specs,
            'power_curve_data': power_curve_df,
            'wrf_df': wrf_enhanced,
            'scada_df': scada_enhanced,
            'timestamps': wrf_enhanced['timestamp'].values if 'timestamp' in wrf_enhanced.columns else None,
            'temporal_features': wrf_enhanced[['hour', 'day_of_week', 'month', 'season']].values 
                               if all(col in wrf_enhanced.columns for col in ['hour', 'day_of_week', 'month', 'season'])
                               else None
        }
        
        print("Preprocessing completed successfully!")
        return processed_data
    
    def validate_data_quality(self, processed_data: Dict) -> Dict:
        """
        Validate the quality of processed data and provide statistics.
        """
        quality_report = {
            'wrf_nan_percentage': 0,
            'scada_nan_percentage': 0,
            'target_nan_percentage': 0,
            'data_completeness': 0,
            'outlier_percentage': 0,
            'temporal_coverage': 0
        }
        
        # Check for NaN values
        if processed_data['wrf_features'] is not None:
            wrf_nan_pct = np.isnan(processed_data['wrf_features']).sum() / processed_data['wrf_features'].size * 100
            quality_report['wrf_nan_percentage'] = wrf_nan_pct
        
        if processed_data['scada_features'] is not None:
            scada_nan_pct = np.isnan(processed_data['scada_features']).sum() / processed_data['scada_features'].size * 100
            quality_report['scada_nan_percentage'] = scada_nan_pct
        
        if processed_data['targets'] is not None:
            target_nan_pct = np.isnan(processed_data['targets']).sum() / len(processed_data['targets']) * 100
            quality_report['target_nan_percentage'] = target_nan_pct
        
        # Data completeness
        expected_samples = len(processed_data['turbine_features']) * len(set(processed_data['wrf_df']['turbine_id']))
        actual_samples = len(processed_data['wrf_features'])
        quality_report['data_completeness'] = (actual_samples / expected_samples) * 100
        
        return quality_report
