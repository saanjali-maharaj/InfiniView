"""
Implementation of LRNN layer. 
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import numpy as np
from typing import Optional, Tuple

from .block_diagonal_layer import BlockDiagonalLayer

class LRNNLayer(nn.Module):
    """
    LRNN layer supporting Flexible, Shared Projection, and Shared Activation versions.

    Args:
        input_features (int): Number of input features.
        output_features (int): Number of output features.
        projection_activation (nn.Module): Pre-instantiated activation module.
        product_mlp_activation (nn.Module): Pre-instantiated activation module.
        lrnn_version (str, optional): Options are 'flexible', 'shared_projection', 'shared_activation'.
            Defaults to 'flexible'.
        dbar (int, optional): Number of univariate functions in the product structured LRNN activation.
            Defaults to 10.
        depth (int, optional): Depth (number of hidden layers) of the MLPs used for the 
            product-structured LRNN activation. Defaults to 1.
        height (int, optional): Height (number of neurons in each hidden layer) of the MLPs used for the 
            product structured LRNN activation. Defaults to 5.
        residual (bool, optional): Whether to use residual projections. Defaults to False.
        inr_mode (bool, optional): If INR mode is selected, trigger appropriate initialization schemes.
            Defaults to True.
        is_first_layer (bool, optional): Whether this is the first layer in the network.
            If true omega is used to initialize projection layer (used only in inr_mode).
            Defaults to False.
        omega (float, optional): Omega value for the projection map (used only in inr_mode).
            Defaults to 30.0.
        hidden_omega (float, optional): Omega value for all other layers (used only in inr_mode).
            Defaults to 30.0.
        use_checkpointing (bool, optional): Whether to use checkpointing for memory efficiency.
            Defaults to True.
        
    Attributes:
        input_features (int): Number of input features.
        output_features (int): Number of output features.
        projection_activation (nn.Module): Activation function for the projection layer.
        product_mlp_activation (nn.Module): Activation function for the product-structured MLP activation.
        dbar (int): Number of univariate functions in the product structured LRNN activation.
        residual (bool): Whether to use residual projections.
        gamma (float): Scaling factor used for the product-structured LRNN activation.
        gmlp_layers (nn.ModuleList): List of g_mlp layers.
        use_checkpointing (bool): Whether to use checkpointing for memory efficiency.
        W (nn.Linear or BlockDiagonalLinear): Linear layer for the projection map.
        residual_projection (Optional[Union[nn.Linear, BlockDiagonalLayer]]): Linear layer or BlockDiagonalLayer 
            for the residual projection if residual is True.
        
    Raises: 
        ValueError: If lrnn_version is not one of the specified options.
        AssertionError: If inr_mode is True and omega or hidden_omega is None.
    """
    def __init__(
        self,
        input_features: int,
        output_features: int,
        projection_activation: nn.Module,
        product_mlp_activation: nn.Module,
        lrnn_version: str = "flexible",
        dbar: int = 10,
        depth: int = 1,
        height: int = 5,
        residual: bool = False,
        inr_mode: bool = True,
        is_first_layer: bool = False,
        omega: Optional[float] = 30.0,
        hidden_omega: Optional[float] = 30.0,
        use_checkpointing: bool = True,
    ):
        super().__init__()
        
        if lrnn_version not in ["flexible", "shared_projection", "shared_activation"]:
            raise ValueError(f"Invalid LRNN version: {lrnn_version}. Choose from 'flexible', 'shared_projection', or 'shared_activation'.")
        if inr_mode: 
            print("INR mode enabled for LRNNLayer.")
            assert omega is not None, "omega must be provided for INR mode."
            assert hidden_omega is not None, "hidden_omega must be provided for INR mode."

        self.input_features = input_features
        self.output_features = output_features
        self.projection_activation = projection_activation
        self.product_mlp_activation = product_mlp_activation
        self.dbar = dbar
        self.gamma = 1.0 / np.sqrt(self.dbar) 
        self.residual = residual
        self.use_checkpointing = use_checkpointing
        self.residual_projection = None

        if lrnn_version == 'shared_projection':                                          
            self.W = nn.Linear(input_features, dbar)
        else:
            self.W = nn.Linear(input_features, output_features * dbar)
            
        if inr_mode:                                        # Initialize weights of projection map following SIREN
            with torch.no_grad():  
                if is_first_layer:   
                    self.W.weight.uniform_(-1 / self.input_features, 1 / self.input_features)
                else:               
                    self.W.weight.uniform_(-np.sqrt(6 / self.input_features) / omega, np.sqrt(6 / self.input_features) / omega)               

        if lrnn_version == 'shared_activation':
            total_networks = dbar
        else:
            total_networks = output_features * dbar
        self.gmlp_layers = nn.ModuleList([
              BlockDiagonalLayer(total_networks, 1, height, activation=product_mlp_activation, omega=hidden_omega, 
                                 bias_flag=True, inr_mode=inr_mode),
            *[BlockDiagonalLayer(total_networks, height, height, activation=product_mlp_activation, omega=hidden_omega, 
                                 bias_flag=True, inr_mode=inr_mode) for _ in range(depth - 1)],
              BlockDiagonalLayer(total_networks, height, 1, activation=nn.Identity(), omega=hidden_omega, 
                                 bias_flag=False, inr_mode=inr_mode)
        ])        
        if lrnn_version == "flexible":
            self._preprocess_gmlp_input = lambda x_proj: x_proj                                 # Input to g_mlp: (batch_size, output_features * dbar)
        elif lrnn_version == "shared_projection":
            self._preprocess_gmlp_input = lambda x_proj: x_proj.repeat(1, self.output_features) # Input to g_mlp: (batch_size, output_features * dbar)
        elif lrnn_version == "shared_activation":
            self._preprocess_gmlp_input = lambda x_proj: x_proj.view(-1, self.dbar)             # Input to g_mlp: (batch_size * output_features, dbar)

        if (residual):
            if lrnn_version == 'shared_projection':
                self.residual_projection = nn.Linear(dbar, output_features)
            else:
                self.residual_projection = BlockDiagonalLayer(output_features, dbar, 1, activation=nn.Identity(), omega=hidden_omega, 
                                                              bias_flag=True, inr_mode=inr_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the LRNN layer.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_features).
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_features).
        """

        if x.dim() != 2:
            raise ValueError(f"Input tensor must be 2D, but got {x.dim()}D tensor.")

        if self.training and self.use_checkpointing:
            gmlp_output, out_residual = checkpoint(self._project_and_gmlp_block, x, use_reentrant=False)
        else:
            gmlp_output, out_residual = self._project_and_gmlp_block(x)
            
        gmlp_output = self.gamma * gmlp_output.view(-1, self.output_features, self.dbar)  # Shape (batch_size, output_features, dbar)
        
        out_prod = torch.prod((1.0 + gmlp_output), dim=2)

        if self.residual:
            return out_prod + out_residual
        else:
            return out_prod
                
    def _project_and_gmlp_block(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Project input, apply projection_activation, compute residual (if needed), and pass through g_mlp layers.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_features).
        
        Returns:
            torch.Tensor: Output tensor 
                - shape (batch_size, output_features * dbar) for lrnn_version 'flexible' or 'shared_projection'
                - shape (batch_size * output_features, dbar) for lrnn_version 'shared_activation'
            torch.Tensor: Residual value if residual is True, else None.
        """
        x_proj = self.projection_activation(self.W(x)) 

        out_residual = None 
        if self.residual:
            out_residual = self.residual_projection(x_proj)

        x_proj = self._preprocess_gmlp_input(x_proj) 
        
        gmlp_output = x_proj
        for layer in self.gmlp_layers:
            gmlp_output = layer(gmlp_output)
        
        return gmlp_output, out_residual
            