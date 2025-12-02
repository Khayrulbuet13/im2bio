"""
BiomassRegressor - Lightweight CNN for biomass prediction from SAM3 features
"""
import torch
import torch.nn as nn


class BiomassRegressor(nn.Module):
    """
    Lightweight fully-connected network for biomass prediction.
    
    Takes SAM3 feature vectors as input and predicts 5 biomass targets:
    - Dry_Total_g
    - GDM_g
    - Dry_Green_g
    - Dry_Dead_g
    - Dry_Clover_g
    """
    
    def __init__(self, input_dim=256, hidden_dims=[512, 256, 128], dropout=0.3):
        """
        Args:
            input_dim: Dimension of SAM3 features (default 256)
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.num_targets = 5  # 5 biomass targets
        
        # Build the network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer (no activation - regression task)
        layers.append(nn.Linear(prev_dim, self.num_targets))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input features of shape (batch_size, input_dim)
            
        Returns:
            predictions: Tensor of shape (batch_size, 5)
                        [Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
        """
        return self.network(x)
    
    def predict_with_constraints(self, x):
        """
        Forward pass with constraint enforcement.
        
        Enforces:
        - GDM_g = Dry_Green_g + Dry_Clover_g
        - Dry_Total_g = GDM_g + Dry_Dead_g
        
        Args:
            x: Input features of shape (batch_size, input_dim)
            
        Returns:
            predictions: Tensor of shape (batch_size, 5) with constraints enforced
        """
        # Get raw predictions
        preds = self.forward(x)
        
        # Extract predictions (indices: 0=Total, 1=GDM, 2=Green, 3=Dead, 4=Clover)
        dry_total = preds[:, 0]
        gdm = preds[:, 1]
        dry_green = preds[:, 2]
        dry_dead = preds[:, 3]
        dry_clover = preds[:, 4]
        
        # Enforce constraints by averaging predictions
        # GDM_g = Dry_Green_g + Dry_Clover_g
        gdm_constrained = (gdm + dry_green + dry_clover) / 2.0
        dry_green_constrained = (dry_green + gdm - dry_clover) / 2.0
        dry_clover_constrained = (dry_clover + gdm - dry_green) / 2.0
        
        # Ensure non-negative
        gdm_constrained = torch.clamp(gdm_constrained, min=0)
        dry_green_constrained = torch.clamp(dry_green_constrained, min=0)
        dry_clover_constrained = torch.clamp(dry_clover_constrained, min=0)
        
        # Dry_Total_g = GDM_g + Dry_Dead_g
        dry_total_constrained = (dry_total + gdm_constrained + dry_dead) / 2.0
        dry_dead_constrained = (dry_dead + dry_total - gdm_constrained) / 2.0
        
        # Ensure non-negative
        dry_total_constrained = torch.clamp(dry_total_constrained, min=0)
        dry_dead_constrained = torch.clamp(dry_dead_constrained, min=0)
        
        # Stack back together
        constrained_preds = torch.stack([
            dry_total_constrained,
            gdm_constrained,
            dry_green_constrained,
            dry_dead_constrained,
            dry_clover_constrained
        ], dim=1)
        
        return constrained_preds


def create_model(input_dim=256, hidden_dims=[512, 256, 128], dropout=0.3):
    """
    Factory function to create a BiomassRegressor model.
    
    Args:
        input_dim: Dimension of input features
        hidden_dims: List of hidden layer dimensions
        dropout: Dropout probability
        
    Returns:
        BiomassRegressor model
    """
    return BiomassRegressor(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout
    )

