import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import pandas as pd

class PowerCurveConstraints:
    """
    Physics-based power curve constraints for turbine power forecasting.
    Implements industry-standard power curve models and physical limitations.
    """
    
    def __init__(self, turbine_models: Dict[str, Dict] = None):
        """
        Initialize power curve constraints with turbine model specifications.
        
        Args:
            turbine_models: Dictionary with turbine model specifications
                          Format: {model_name: {'rated_power': MW, 'cut_in': m/s, 'cut_out': m/s, 'rated_wind': m/s}}
        """
        # Default turbine specifications if none provided
        self.default_specs = {
            'cut_in_speed': 3.0,      # m/s - minimum wind speed for power generation
            'cut_out_speed': 25.0,    # m/s - maximum wind speed for safe operation
            'rated_wind_speed': 12.0, # m/s - wind speed at rated power
            'rated_power': 2000.0,    # kW - maximum power output
            'air_density': 1.225,     # kg/m³ - standard air density at sea level
            'cp_max': 0.45,           # Theoretical maximum power coefficient (Betz limit ≈ 0.59)
            'tip_speed_ratio_opt': 7.0 # Optimal tip speed ratio
        }
        
        self.turbine_models = turbine_models or {}
        
    def theoretical_power_curve(self, wind_speed: torch.Tensor, 
                               rotor_diameter: torch.Tensor,
                               air_density: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Calculate theoretical power output based on wind speed and turbine specifications.
        
        P = 0.5 * ρ * A * Cp * v³
        Where: ρ = air density, A = rotor swept area, Cp = power coefficient, v = wind speed
        """
        if air_density is None:
            air_density = torch.full_like(wind_speed, self.default_specs['air_density'])
        
        # Calculate rotor swept area
        rotor_area = np.pi * (rotor_diameter / 2) ** 2
        
        # Power coefficient curve (simplified cubic approximation)
        # Cp varies with tip speed ratio and pitch angle, here simplified as function of wind speed
        cp_curve = self._calculate_power_coefficient(wind_speed)
        
        # Calculate power: P = 0.5 * ρ * A * Cp * v³
        power = 0.5 * air_density * rotor_area * cp_curve * (wind_speed ** 3)
        
        # Convert from Watts to kW
        power = power / 1000.0
        
        return power
    
    def _calculate_power_coefficient(self, wind_speed: torch.Tensor) -> torch.Tensor:
        """
        Calculate power coefficient as a function of wind speed.
        Uses a simplified model based on typical turbine characteristics.
        """
        # Normalized wind speed (0 to 1 for cut_in to rated_wind_speed)
        normalized_speed = torch.clamp(
            (wind_speed - self.default_specs['cut_in_speed']) / 
            (self.default_specs['rated_wind_speed'] - self.default_specs['cut_in_speed']),
            0, 1
        )
        
        # Power coefficient curve: starts at 0, peaks around 0.8-0.9 normalized speed
        cp = self.default_specs['cp_max'] * (
            4 * normalized_speed * (1 - normalized_speed) ** 3 +
            0.22 * (1 - torch.cos(np.pi * normalized_speed))
        )
        
        return cp
    
    def apply_physical_constraints(self, wind_speed: torch.Tensor, 
                                 predicted_power: torch.Tensor,
                                 turbine_specs: torch.Tensor) -> torch.Tensor:
        """
        Apply physical constraints to predicted power output.
        """
        batch_size = wind_speed.size(0)
        constrained_power = predicted_power.clone()
        
        # Extract turbine specifications
        # Assuming turbine_specs format: [elevation, rotor_diameter, lat, long, model_id, ...]
        rotor_diameter = turbine_specs[:, 1] if turbine_specs.size(1) > 1 else torch.full((batch_size,), 100.0)
        elevation = turbine_specs[:, 0] if turbine_specs.size(1) > 0 else torch.zeros(batch_size)
        
        # Air density correction for elevation
        air_density = self._calculate_air_density(elevation)
        
        # Calculate theoretical maximum power
        theoretical_max = self.theoretical_power_curve(wind_speed, rotor_diameter, air_density)
        
        # Apply cut-in speed constraint (zero power below cut-in)
        cut_in_mask = wind_speed < self.default_specs['cut_in_speed']
        constrained_power[cut_in_mask] = 0.0
        
        # Apply cut-out speed constraint (zero power above cut-out)
        cut_out_mask = wind_speed > self.default_specs['cut_out_speed']
        constrained_power[cut_out_mask] = 0.0
        
        # Apply maximum theoretical power constraint
        constrained_power = torch.min(constrained_power, theoretical_max)
        
        # Apply rated power constraint
        rated_power_limit = torch.full_like(constrained_power, self.default_specs['rated_power'])
        constrained_power = torch.min(constrained_power, rated_power_limit)
        
        # Ensure non-negative power
        constrained_power = torch.clamp(constrained_power, min=0.0)
        
        return constrained_power
    
    def _calculate_air_density(self, elevation: torch.Tensor, 
                              temperature: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Calculate air density based on elevation and temperature.
        Uses barometric formula for elevation correction.
        """
        # Standard temperature (15°C = 288.15 K) if not provided
        if temperature is None:
            temperature = torch.full_like(elevation, 288.15)
        else:
            temperature = temperature + 273.15  # Convert Celsius to Kelvin
        
        # Sea level pressure (Pa)
        p0 = 101325.0
        
        # Temperature lapse rate (K/m)
        L = 0.0065
        
        # Gas constant for dry air (J/(kg·K))
        R = 287.058
        
        # Gravitational acceleration (m/s²)
        g = 9.80665
        
        # Calculate pressure at elevation using barometric formula
        pressure = p0 * (1 - L * elevation / 288.15) ** (g / (R * L))
        
        # Calculate air density: ρ = P / (R * T)
        air_density = pressure / (R * temperature)
        
        return air_density
    
    def calculate_physics_loss(self, wind_speed: torch.Tensor, 
                             predicted_power: torch.Tensor,
                             turbine_specs: torch.Tensor,
                             power_curve_data: Optional[pd.DataFrame] = None) -> torch.Tensor:
        """
        Calculate physics-based loss to enforce power curve adherence.
        """
        # Extract rotor diameter
        rotor_diameter = turbine_specs[:, 1] if turbine_specs.size(1) > 1 else torch.full_like(wind_speed, 100.0)
        elevation = turbine_specs[:, 0] if turbine_specs.size(1) > 0 else torch.zeros_like(wind_speed)
        
        # Calculate air density
        air_density = self._calculate_air_density(elevation)
        
        # Calculate theoretical power
        theoretical_power = self.theoretical_power_curve(wind_speed, rotor_diameter, air_density)
        
        # Power curve adherence loss
        power_curve_loss = F.mse_loss(predicted_power, theoretical_power.detach())
        
        # Physical constraint violations
        violation_loss = torch.tensor(0.0, device=predicted_power.device)
        
        # Violation 1: Negative power
        negative_power_penalty = torch.sum(torch.clamp(-predicted_power, min=0) ** 2)
        violation_loss += negative_power_penalty
        
        # Violation 2: Power above theoretical maximum
        excess_power = predicted_power - theoretical_power
        excess_power_penalty = torch.sum(torch.clamp(excess_power, min=0) ** 2)
        violation_loss += 0.5 * excess_power_penalty
        
        # Violation 3: Power generation below cut-in speed
        cut_in_mask = wind_speed < self.default_specs['cut_in_speed']
        cut_in_violation = torch.sum((predicted_power[cut_in_mask] ** 2)) if cut_in_mask.any() else torch.tensor(0.0)
        violation_loss += cut_in_violation
        
        # Violation 4: Power generation above cut-out speed
        cut_out_mask = wind_speed > self.default_specs['cut_out_speed']
        cut_out_violation = torch.sum((predicted_power[cut_out_mask] ** 2)) if cut_out_mask.any() else torch.tensor(0.0)
        violation_loss += cut_out_violation
        
        # Combine losses with appropriate weighting
        total_physics_loss = power_curve_loss + 0.1 * violation_loss
        
        return total_physics_loss
    
    def validate_power_curve_data(self, power_curve_df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean power curve data.
        """
        required_cols = ['turbine_model', 'wind_speed', 'power_output']
        missing_cols = [col for col in required_cols if col not in power_curve_df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required power curve columns: {missing_cols}")
        
        # Remove invalid data points
        valid_mask = (
            (power_curve_df['wind_speed'] >= 0) & 
            (power_curve_df['wind_speed'] <= 50) &
            (power_curve_df['power_output'] >= 0) &
            (power_curve_df['power_output'] <= 10000)  # Reasonable upper limit
        )
        
        cleaned_df = power_curve_df[valid_mask].copy()
        
        # Sort by turbine model and wind speed
        cleaned_df = cleaned_df.sort_values(['turbine_model', 'wind_speed'])
        
        return cleaned_df
    
    def interpolate_power_curve(self, wind_speeds: torch.Tensor,
                               power_curve_data: pd.DataFrame,
                               turbine_model: str) -> torch.Tensor:
        """
        Interpolate power curve data for given wind speeds and turbine model.
        """
        # Filter data for specific turbine model
        model_data = power_curve_data[power_curve_data['turbine_model'] == turbine_model]
        
        if len(model_data) == 0:
            # Fallback to theoretical curve if no data available
            rotor_diameter = torch.full_like(wind_speeds, 100.0)  # Default diameter
            return self.theoretical_power_curve(wind_speeds, rotor_diameter)
        
        # Extract wind speeds and power values
        curve_wind_speeds = torch.tensor(model_data['wind_speed'].values, dtype=torch.float32)
        curve_powers = torch.tensor(model_data['power_output'].values, dtype=torch.float32)
        
        # Interpolate power values for given wind speeds
        interpolated_powers = torch.zeros_like(wind_speeds)
        
        for i, ws in enumerate(wind_speeds):
            # Find surrounding points for interpolation
            if ws <= curve_wind_speeds[0]:
                interpolated_powers[i] = curve_powers[0]
            elif ws >= curve_wind_speeds[-1]:
                interpolated_powers[i] = curve_powers[-1]
            else:
                # Linear interpolation
                idx = torch.searchsorted(curve_wind_speeds, ws)
                if idx > 0:
                    ws_low, ws_high = curve_wind_speeds[idx-1], curve_wind_speeds[idx]
                    power_low, power_high = curve_powers[idx-1], curve_powers[idx]
                    
                    # Linear interpolation formula
                    alpha = (ws - ws_low) / (ws_high - ws_low)
                    interpolated_powers[i] = power_low + alpha * (power_high - power_low)
        
        return interpolated_powers

class TurbinePhysicsValidator:
    """
    Validator for turbine physics and operational constraints.
    """
    
    def __init__(self):
        self.operational_limits = {
            'min_wind_speed': 0.0,
            'max_wind_speed': 50.0,
            'min_temperature': -40.0,  # °C
            'max_temperature': 60.0,   # °C
            'min_pressure': 80000.0,   # Pa
            'max_pressure': 110000.0,  # Pa
            'min_power': 0.0,          # kW
            'max_power': 10000.0,      # kW (10 MW turbines)
        }
    
    def validate_inputs(self, wrf_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Validate and clamp input data to physically reasonable ranges.
        """
        validated_data = {}
        
        for key, tensor in wrf_data.items():
            if 'windspeed' in key.lower():
                validated_data[key] = torch.clamp(
                    tensor, 
                    self.operational_limits['min_wind_speed'], 
                    self.operational_limits['max_wind_speed']
                )
            elif 'temp' in key.lower():
                validated_data[key] = torch.clamp(
                    tensor,
                    self.operational_limits['min_temperature'],
                    self.operational_limits['max_temperature']
                )
            elif 'pressure' in key.lower():
                validated_data[key] = torch.clamp(
                    tensor,
                    self.operational_limits['min_pressure'],
                    self.operational_limits['max_pressure']
                )
            elif 'power' in key.lower():
                validated_data[key] = torch.clamp(
                    tensor,
                    self.operational_limits['min_power'],
                    self.operational_limits['max_power']
                )
            else:
                validated_data[key] = tensor
        
        return validated_data
    
    def check_numerical_stability(self, tensor: torch.Tensor, name: str = "tensor") -> bool:
        """
        Check if tensor values are numerically stable (no NaN, Inf, or extreme values).
        """
        if torch.isnan(tensor).any():
            print(f"Warning: NaN detected in {name}")
            return False
        
        if torch.isinf(tensor).any():
            print(f"Warning: Inf detected in {name}")
            return False
        
        if torch.abs(tensor).max() > 1e6:
            print(f"Warning: Extreme values detected in {name} (max: {torch.abs(tensor).max().item()})")
            return False
        
        return True
    
    def stabilize_gradients(self, loss: torch.Tensor, max_norm: float = 1.0) -> torch.Tensor:
        """
        Apply gradient stabilization techniques to prevent numerical instabilities.
        """
        # Clamp loss to reasonable range
        stabilized_loss = torch.clamp(loss, min=-1e6, max=1e6)
        
        # Check for NaN and replace with large finite value
        if torch.isnan(stabilized_loss):
            stabilized_loss = torch.tensor(1e3, requires_grad=True)
        
        return stabilized_loss
