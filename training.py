import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from typing import Dict, List, Tuple, Optional
import copy
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class TurbineTrainer:
    """
    Comprehensive training pipeline for the physics-informed turbine GNN.
    """
    
    def __init__(self, model: nn.Module, learning_rate: float = 0.001, 
                 physics_weight: float = 0.3, power_curve_weight: float = 0.2,
                 grad_clip: float = 1.0, device: str = None):
        self.model = model
        self.physics_weight = physics_weight
        self.power_curve_weight = power_curve_weight
        self.grad_clip = grad_clip
        
        # Device setup
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5,
            amsgrad=True
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.7,
            patience=10,
            verbose=True,
            min_lr=1e-6
        )
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        self.huber_loss = nn.HuberLoss(delta=1.0)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0
        
    def compute_combined_loss(self, predictions: Dict, targets: torch.Tensor,
                            turbine_specs: torch.Tensor, power_curve_data: Optional[Dict] = None) -> Dict:
        """
        Compute combined loss with physics constraints and power curve adherence.
        """
        power_pred = predictions['power_prediction']
        raw_pred = predictions['raw_prediction']
        physics_loss = predictions['physics_loss']
        
        # Main supervised loss
        supervised_loss = self.huber_loss(power_pred, targets)
        
        # Physics-based loss (already computed in model)
        physics_constraint_loss = physics_loss
        
        # Power curve adherence loss
        power_curve_loss = torch.tensor(0.0, device=self.device)
        if power_curve_data is not None:
            # Compute deviation from expected power curve
            # This is a simplified version - in practice, you'd use the actual power curve data
            wind_speed = turbine_specs[:, 0] if turbine_specs.size(1) > 0 else torch.ones_like(targets)
            expected_power = self._compute_expected_power(wind_speed, turbine_specs)
            power_curve_loss = self.mae_loss(power_pred, expected_power.detach())
        
        # Regularization losses
        gradient_penalty = self._compute_gradient_penalty(predictions['node_embeddings'])
        
        # Physical constraint violations
        physical_violation = self._compute_physical_violations(power_pred, turbine_specs)
        
        # Combined loss
        total_loss = (
            supervised_loss +
            self.physics_weight * physics_constraint_loss +
            self.power_curve_weight * power_curve_loss +
            0.01 * gradient_penalty +
            0.1 * physical_violation
        )
        
        return {
            'total_loss': total_loss,
            'supervised_loss': supervised_loss,
            'physics_loss': physics_constraint_loss,
            'power_curve_loss': power_curve_loss,
            'gradient_penalty': gradient_penalty,
            'physical_violation': physical_violation
        }
    
    def _compute_expected_power(self, wind_speed: torch.Tensor, turbine_specs: torch.Tensor) -> torch.Tensor:
        """
        Compute expected power output based on simplified power curve.
        """
        # Simplified power curve: P = 0.5 * rho * A * Cp * v^3
        # Where rho = air density, A = rotor area, Cp = power coefficient, v = wind speed
        
        rotor_diameter = turbine_specs[:, 1] if turbine_specs.size(1) > 1 else torch.ones_like(wind_speed) * 100
        rotor_area = np.pi * (rotor_diameter / 2) ** 2
        
        # Simplified calculation
        air_density = 1.225  # kg/m^3
        power_coefficient = 0.4  # Typical value
        
        expected_power = 0.5 * air_density * rotor_area * power_coefficient * (wind_speed ** 3)
        
        # Apply cut-in and cut-out speeds
        cut_in_speed = 3.0
        cut_out_speed = 25.0
        
        mask_cut_in = wind_speed < cut_in_speed
        mask_cut_out = wind_speed > cut_out_speed
        
        expected_power[mask_cut_in] = 0.0
        expected_power[mask_cut_out] = 0.0
        
        # Normalize to reasonable range
        expected_power = torch.clamp(expected_power / 1000.0, 0, 5000)  # Convert to kW
        
        return expected_power
    
    def _compute_gradient_penalty(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient penalty for regularization.
        """
        # L2 regularization on embeddings
        return torch.norm(embeddings, p=2, dim=1).mean()
    
    def _compute_physical_violations(self, power_pred: torch.Tensor, turbine_specs: torch.Tensor) -> torch.Tensor:
        """
        Compute violations of physical constraints.
        """
        violations = torch.tensor(0.0, device=self.device)
        
        # Non-negative power constraint
        negative_power_penalty = torch.clamp(-power_pred, min=0).sum()
        
        # Maximum power constraint (simplified)
        max_power = 5000.0  # Assume max 5MW turbines
        excess_power_penalty = torch.clamp(power_pred - max_power, min=0).sum()
        
        violations = negative_power_penalty + excess_power_penalty
        
        return violations
    
    def create_data_loaders(self, processed_data: Dict, batch_size: int = 32, 
                           train_ratio: float = 0.8) -> Tuple[DataLoader, DataLoader]:
        """
        Create training and validation data loaders.
        """
        from data_loader import TurbineDataset
        
        # Prepare data
        wrf_features = processed_data['wrf_features']
        scada_features = processed_data.get('scada_features', None)
        turbine_features = processed_data['turbine_features']
        targets = processed_data['targets']
        edge_index = processed_data['edge_index']
        
        # Create turbine IDs (assuming sequential)
        num_samples = len(targets) if targets is not None else len(wrf_features)
        turbine_ids = list(range(num_samples))
        
        # Create dataset
        dataset = TurbineDataset(
            wrf_features=wrf_features,
            scada_features=scada_features,
            turbine_features=turbine_features,
            targets=targets,
            edge_index=edge_index,
            turbine_ids=turbine_ids
        )
        
        # Split dataset
        train_size = int(train_ratio * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 for Windows compatibility
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        return train_loader, val_loader
    
    def train_epoch(self, processed_data: Dict, batch_size: int = 32) -> Tuple[float, float]:
        """
        Train for one epoch.
        """
        # Create data loaders
        train_loader, val_loader = self.create_data_loaders(processed_data, batch_size)
        
        # Training phase
        self.model.train()
        train_losses = []
        
        for batch_idx, batch_data in enumerate(train_loader):
            try:
                # Move data to device
                for key in batch_data:
                    if isinstance(batch_data[key], torch.Tensor):
                        batch_data[key] = batch_data[key].to(self.device)
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass
                predictions = self.model(batch_data)
                
                # Compute loss
                loss_dict = self.compute_combined_loss(
                    predictions, 
                    batch_data['targets'],
                    batch_data['turbine_features'],
                    processed_data.get('power_curve_data', None)
                )
                
                total_loss = loss_dict['total_loss']
                
                # Check for NaN loss
                if torch.isnan(total_loss):
                    print(f"Warning: NaN loss detected at batch {batch_idx}")
                    continue
                
                # Backward pass
                total_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                # Update weights
                self.optimizer.step()
                
                train_losses.append(total_loss.item())
                
            except Exception as e:
                print(f"Error in batch {batch_idx}: {str(e)}")
                continue
        
        # Validation phase
        self.model.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch_data in val_loader:
                try:
                    # Move data to device
                    for key in batch_data:
                        if isinstance(batch_data[key], torch.Tensor):
                            batch_data[key] = batch_data[key].to(self.device)
                    
                    # Forward pass
                    predictions = self.model(batch_data)
                    
                    # Compute loss
                    loss_dict = self.compute_combined_loss(
                        predictions,
                        batch_data['targets'],
                        batch_data['turbine_features'],
                        processed_data.get('power_curve_data', None)
                    )
                    
                    val_loss = loss_dict['total_loss']
                    
                    if not torch.isnan(val_loss):
                        val_losses.append(val_loss.item())
                        
                except Exception as e:
                    print(f"Error in validation: {str(e)}")
                    continue
        
        # Calculate average losses
        avg_train_loss = np.mean(train_losses) if train_losses else float('inf')
        avg_val_loss = np.mean(val_losses) if val_losses else float('inf')
        
        # Update learning rate
        self.scheduler.step(avg_val_loss)
        
        # Save best model
        if avg_val_loss < self.best_val_loss:
            self.best_val_loss = avg_val_loss
            self.best_model_state = copy.deepcopy(self.model.state_dict())
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        # Store history
        self.train_losses.append(avg_train_loss)
        self.val_losses.append(avg_val_loss)
        
        return avg_train_loss, avg_val_loss
    
    def should_stop_early(self, val_loss: float, patience: int) -> bool:
        """
        Check if training should stop early.
        """
        return self.patience_counter >= patience
    
    def evaluate_model(self, processed_data: Dict, batch_size: int = 32) -> Dict:
        """
        Evaluate model performance on validation data.
        """
        _, val_loader = self.create_data_loaders(processed_data, batch_size)
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_data in val_loader:
                # Move data to device
                for key in batch_data:
                    if isinstance(batch_data[key], torch.Tensor):
                        batch_data[key] = batch_data[key].to(self.device)
                
                # Forward pass
                predictions = self.model(batch_data)
                power_pred = predictions['power_prediction']
                
                all_predictions.append(power_pred.cpu().numpy())
                all_targets.append(batch_data['targets'].cpu().numpy())
        
        # Concatenate results
        predictions = np.concatenate(all_predictions)
        targets = np.concatenate(all_targets)
        
        # Calculate metrics
        metrics = {
            'mse': mean_squared_error(targets, predictions),
            'rmse': np.sqrt(mean_squared_error(targets, predictions)),
            'mae': mean_absolute_error(targets, predictions),
            'r2': r2_score(targets, predictions),
            'mape': np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
        }
        
        return metrics, predictions, targets
    
    def save_checkpoint(self, filepath: str, epoch: int, additional_info: Dict = None):
        """
        Save training checkpoint.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        if additional_info:
            checkpoint.update(additional_info)
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """
        Load training checkpoint.
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        
        print(f"Checkpoint loaded from {filepath}")
        return checkpoint['epoch']
