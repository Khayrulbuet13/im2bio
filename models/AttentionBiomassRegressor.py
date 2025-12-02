"""
AttentionBiomassRegressor - Attention-based network for biomass prediction

This model uses multi-scale features from SAM3 and learns target-specific
attention weights to determine which scales are important for each biomass target.
"""
import torch
import torch.nn as nn


class AttentionBiomassRegressor(nn.Module):
    """
    Attention-based regressor for biomass prediction from multi-scale features.
    
    Takes multi-scale SAM3 features as input and predicts 5 biomass targets:
    - Dry_Total_g
    - GDM_g
    - Dry_Green_g
    - Dry_Dead_g
    - Dry_Clover_g
    
    Key innovation: Each target has a learnable query that attends to all scales,
    allowing the model to learn which scales are important for each target.
    """
    
    def __init__(
        self, 
        feature_dim=256, 
        num_scales=4, 
        num_heads=8, 
        dropout=0.3,
        hidden_dim=128
    ):
        """
        Args:
            feature_dim: Dimension of features per scale (default 256)
            num_scales: Number of scales in the feature pyramid (default 4)
            num_heads: Number of attention heads (default 8)
            dropout: Dropout probability (default 0.3)
            hidden_dim: Hidden dimension for regression heads (default 128)
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_scales = num_scales
        self.num_targets = 5  # 5 biomass targets
        
        # Multi-head attention for scale aggregation
        # Each target query attends to all scale features
        self.scale_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Learnable query for each target
        # These queries learn to attend to relevant scales for each target
        self.target_queries = nn.Parameter(
            torch.randn(self.num_targets, feature_dim)
        )
        
        # Initialize queries with Xavier initialization
        nn.init.xavier_uniform_(self.target_queries)
        
        # Separate regression head for each target
        # Each head takes the attention-aggregated features and predicts one target
        self.regression_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            ) for _ in range(self.num_targets)
        ])
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for head in self.regression_heads:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
    
    def forward(self, multi_scale_features, return_attention=False):
        """
        Forward pass with attention-based scale aggregation.
        
        Args:
            multi_scale_features: Tensor of shape (batch_size, num_scales, feature_dim)
                                 e.g., (B, 4, 256) for 4 scales with 256-dim features
            return_attention: If True, also return attention weights for analysis
            
        Returns:
            predictions: Tensor of shape (batch_size, 5)
                        [Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
            attention_weights: (optional) Tensor of shape (batch_size, num_targets, num_scales)
                              Shows which scales each target attends to
        """
        batch_size = multi_scale_features.size(0)
        
        # Expand target queries for the batch
        # queries shape: (batch_size, num_targets, feature_dim)
        queries = self.target_queries.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Attention: each target query attends to all scale features
        # queries: (B, 5, 256) - 5 target queries
        # multi_scale_features: (B, 4, 256) - 4 scale features (keys and values)
        attended_features, attention_weights = self.scale_attention(
            query=queries,
            key=multi_scale_features,
            value=multi_scale_features
        )
        # attended_features: (B, 5, 256) - aggregated features for each target
        # attention_weights: (B, 5, 4) - attention scores showing scale importance
        
        # Apply regression head to each target's aggregated features
        predictions = []
        for i, head in enumerate(self.regression_heads):
            # Extract features for target i
            target_features = attended_features[:, i, :]  # (B, 256)
            # Predict target value
            pred = head(target_features)  # (B, 1)
            predictions.append(pred)
        
        # Concatenate all predictions
        predictions = torch.cat(predictions, dim=1)  # (B, 5)
        
        if return_attention:
            return predictions, attention_weights
        return predictions
    
    def get_attention_weights(self, multi_scale_features):
        """
        Get attention weights without computing predictions.
        Useful for analyzing which scales matter for each target.
        
        Args:
            multi_scale_features: Tensor of shape (batch_size, num_scales, feature_dim)
            
        Returns:
            attention_weights: Tensor of shape (batch_size, num_targets, num_scales)
        """
        with torch.no_grad():
            _, attention_weights = self.forward(multi_scale_features, return_attention=True)
        return attention_weights
    
    def predict_with_constraints(self, multi_scale_features):
        """
        Forward pass with constraint enforcement.
        
        Enforces biological relationships:
        - GDM_g = Dry_Green_g + Dry_Clover_g
        - Dry_Total_g = GDM_g + Dry_Dead_g
        
        Args:
            multi_scale_features: Tensor of shape (batch_size, num_scales, feature_dim)
            
        Returns:
            predictions: Tensor of shape (batch_size, 5) with constraints enforced
        """
        # Get raw predictions
        preds = self.forward(multi_scale_features)
        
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


def create_attention_model(
    feature_dim=256, 
    num_scales=4, 
    num_heads=8, 
    dropout=0.3,
    hidden_dim=128
):
    """
    Factory function to create an AttentionBiomassRegressor model.
    
    Args:
        feature_dim: Dimension of features per scale
        num_scales: Number of scales in the feature pyramid
        num_heads: Number of attention heads
        dropout: Dropout probability
        hidden_dim: Hidden dimension for regression heads
        
    Returns:
        AttentionBiomassRegressor model
    """
    return AttentionBiomassRegressor(
        feature_dim=feature_dim,
        num_scales=num_scales,
        num_heads=num_heads,
        dropout=dropout,
        hidden_dim=hidden_dim
    )

