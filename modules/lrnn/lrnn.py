"""
Low-rank separated neural networks (LRNNs) in PyTorch.

Top-level PyTorch class for LRNNs with support for flexible, shared projections and activations versions.
This class also provides support for implicit neural representations (INR) using SIREN and SPDER activations
and other custom activations.

"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Union, Callable

from .lrnn_layer import LRNNLayer 
from .local_activations import create_activation_module

class LRNN(nn.Module):
    """
    PyTorch class for LRNNs.
    
    This provides support for flexible, shared projection and shared activation versions of LRNNs.
    
    The class works with standard PyTorch activations, user defined activations, and SIREN (sin(x)), 
    SPDER (sin(x) * sqrt(|x|), sin(x) * arctan(x))) for learning implicit neural representations (INR). 
    See local_activations.py for more details.
    
    Args:
        input_features (int): Number of input features to the network.
        output_features (int): Number of output features from the network.
        ranks (List[int]): List of ranks for each LRNN hidden layer. The length of this list determines the number of hidden layers. 
            The network architecture will be [input_features, ranks[0], ..., ranks[-1], output_features].
        lrnn_version (str, optional): Version of LRNN layer to use. 
            Options are 'flexible', 'shared_projection', 'shared_activation'. Defaults to "flexible".
        dbar (int, optional): Number of univariate functions in the product-structured MLPs within each LRNNLayer. 
            Defaults to 10.
        depth (int, optional): Depth (number of layers) of the MLPs used for the product-structured activations in LRNNLayers. 
            Defaults to 1.
        height (int, optional): Height (number of hidden units per layer) of the MLPs used for the product-structured activations. 
            Defaults to 5.
        residual (bool, optional): Whether to use residual connections within LRNNLayers.
            Defaults to False.
        activation_spec (Union[str, Callable, nn.Module], optional): Activation function specification for product-structured 
            activations. Can be a string like 'relu', 'siren', 'spder_abs', 'spder_arctan', or a callable or an nn.Module instance.
            Defaults to "siren".
        first_omega (float, optional): Omega value for the projection map's activation in the first LRNNLayer.
            Used if activation_spec is either 'siren', 'spder_abs' or 'spder_arctan'.
            Defaults to 30.0.
        hidden_omega (float, optional): Omega value for projection map activations in hidden LRNNLayers and for 
            product-structured MLP activations. Used if activation_spec is either 'siren', 'spder_abs' or 'spder_arctan' 
            Defaults to 30.0.
        use_checkpointing (bool, optional): Whether to use gradient checkpointing for LRNNLayers to save memory.
            Defaults to True.
    
    Attributes:
        input_features (int): Number of input features.
        output_features (int): Number of output features.
        lrnn_version (str): Version of LRNN layer used.
        dbar (int): Number of univariate functions in the product-structured MLPs.
        depth (int): Depth of the product-structured MLPs.
        height (int): Height of the product-structured MLPs.
        residual (bool): Whether to use residual connections. 
        inr_mode (bool): True if activation_spec is either 'siren', 'spder_abs' or 'spder_arctan'.
        layers (torch.nn.ModuleList): List of layers, alternating between LRNNLayer and nn.LayerNorm.
        output_layer (torch.nn.Linear): Final linear layer mapping from the last rank to output_features.

    Raises:
        ValueError: If `lrnn_version` is invalid.
        AssertionError: If `ranks` or `dbar` have invalid values.
            If `first_omega` or `hidden_omega` are not provided when 
            activation_spec is either 'siren', 'spder_abs' or 'spder_arctan' 

    Examples:
    >>> model = LRNN(input_features=2, output_features=1, ranks=[32, 32])
    >>> x = torch.randn(10, 2)
    >>> y = model(x)
    >>> print(y.shape)
    torch.Size([10, 1])
    """
    def __init__(
        self,
        input_features: int,
        output_features: int,
        ranks: List[int],
        lrnn_version: str = "flexible",
        dbar: int = 10,
        depth: int = 1,
        height: int = 5,
        residual: bool = False,
        activation_spec: Union[str, Callable, nn.Module] = "siren",
        first_omega: float = 30.0,
        hidden_omega: float = 30.0,
        use_checkpointing: bool = True,
    ):
        super().__init__()
        
        if lrnn_version not in ["flexible", "shared_projection", "shared_activation"]:
            raise ValueError(f"Invalid LRNN version: {lrnn_version}. Choose from 'flexible', 'shared_projection', or 'shared_activation'.")
        assert len(ranks) >= 1, f"len(ranks) must be greater than or equal to one but got {len(ranks)}"
        assert min(ranks) > 0, f"All ranks must be greater than zero but got {ranks}"
        assert dbar > 0, f"dbar must be greater than zero but got {dbar}"

        self.input_features = input_features
        self.output_features = output_features
        self.ranks = ranks
        self.lrnn_version = lrnn_version
        self.dbar = dbar
        self.depth = depth
        self.height = height
        self.residual = residual
        
        if activation_spec in ["siren", "spder_abs", "spder_arctan"]: 
            self.inr_mode = True                #  set mode to INR for appropriate initialization schemes
            assert first_omega is not None, "first_omega must be provided for INR mode."
            assert hidden_omega is not None, "hidden_omega must be provided for INR mode."
            print(f"Using INR mode with activation_spec: {activation_spec} and omega values: {first_omega}, {hidden_omega}")
        else:
            self.inr_mode = False               #  set mode to non-INR for default initialization schemes
            first_omega = None
            hidden_omega = None
            print(f"Using non-INR mode with activation_spec: {activation_spec}")
            
        if self.inr_mode:                       # The local activations in the product structured MLPs use hidden_omega
            _product_mlp_activation = create_activation_module(activation_spec, hidden_omega)
        else:                                   # Omega values are not used if not in INR mode
            _product_mlp_activation = create_activation_module(activation_spec)

        self.layers = nn.ModuleList()           # LRNN layers input_features -> ranks[0] -> ranks[1] -> ... -> ranks[-1] -> output_features
        _number_hidden_layers = len(ranks)
        _num_inputs = input_features
        for i in range(_number_hidden_layers):
            _is_first_layer = i == 0
            if self.inr_mode:                   # Decide which omega value to use for projection activation 
                _omega = first_omega if _is_first_layer else hidden_omega 
                _current_projection_activation = create_activation_module(activation_spec, _omega)
            else:
                _omega = 1.0 # dummy value
                _current_projection_activation = create_activation_module(activation_spec)

            self.layers.append(
                LRNNLayer(
                    input_features=_num_inputs,
                    output_features=ranks[i],
                    projection_activation=_current_projection_activation,
                    product_mlp_activation=_product_mlp_activation,
                    lrnn_version=lrnn_version,
                    dbar=dbar,
                    depth=depth,
                    height=height,
                    residual=residual,
                    inr_mode=self.inr_mode,
                    is_first_layer=_is_first_layer,
                    omega=_omega,
                    hidden_omega=hidden_omega,
                    use_checkpointing=use_checkpointing
                )
            )
            self.layers.append(nn.LayerNorm(ranks[i]))
            _num_inputs = ranks[i]

        self.output_layer = nn.Linear(ranks[-1], output_features)
        if self.inr_mode:                               # Initialize weights of output layer following SIREN otherwise use default PyTorch initialization
            with torch.no_grad():  
                 self.output_layer.weight.uniform_(-np.sqrt(6 / ranks[-1]) / hidden_omega, 
                                                    np.sqrt(6 / ranks[-1]) / hidden_omega)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the LRNN model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, n_inputs)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, n_outputs)
        """
        output = x
        for layer in self.layers:
            output = layer(output)

        return self.output_layer(output)
    
    def get_activation_maps(
        self, coords_grid: torch.Tensor, 
        layer_idx: int, 
        neuron_indices: List[int]
        ) -> torch.Tensor:
        """
        Generate activation maps for specified neurons in a target LRNNLayer.
        
        This function is designed for use with image data.

        Args:
            coords_grid (torch.Tensor): A tensor of shape (H*W, 2) representing the flattened grid of (x,y) coordinates.
            layer_idx (int): The index of the LRNNLayer within the model's self.layers list.
                self.layers contains [LRNNLayer0, LN0, LRNNLayer1, LN1,...]
                So, LRNNLayer 0 is at self.layers[0], LRNNLayer 1 is at self.layers[2], etc.
            neuron_indices (List[int]): A list of neuron indices (0 to r_k-1) whose activations are desired from 
                the target layer.

        Returns:
            torch.Tensor: A tensor of shape (num_neurons, H*W) containing the flattened activation maps (flattened) for the 
                specified neurons or (num_neurons, H, W) if reshaped before returning.
        """
        
        assert coords_grid.shape[1] == 2, f"coords_grid should have shape (H*W, 2) but got {coords_grid.shape}"
        
        self.eval()
        layer_count = 0
        actual_module_idx = -1
        for i, mod in enumerate(self.layers):                   
            if isinstance(mod, LRNNLayer):  
                if layer_count == layer_idx:
                    actual_module_idx = i
                    target_module = mod
                    break
                layer_count += 1
        
        if actual_module_idx == -1:
            raise ValueError(f"Target LRNNLayer index {layer_idx} not found.")

        activations_capture = {}
        def hook_fn(module, input, output):
            """Select specific neuron_indices from output_features (batch_size, output_features_of_this_layer)"""
            activations_capture['output'] = output.detach()[:, neuron_indices].cpu()

        handle = target_module.register_forward_hook(hook_fn)

        with torch.no_grad():
            current_val = coords_grid
            for i, layer_module in enumerate(self.layers):
                current_val = layer_module(current_val)
                if i == actual_module_idx: # Passed through our target layer
                    break 
                
        handle.remove()
        if 'output' not in activations_capture:
            raise RuntimeError("Hook did not capture activations. Check model structure and target layer.")

        return activations_capture['output'].T    # Transpose: (H*W, num_selected_neurons) -> (num_selected_neurons, H*W)

    def get_num_lrnn_layers(self) -> int:
        """Returns the number of LRNNLayer instances."""
        count = 0
        for layer in self.layers:
            if isinstance(layer, LRNNLayer): 
                count += 1
        return count

    def get_lrnn_layer_output_features(self, layer_idx: int) -> int:
        """Returns the number of output features (neurons) in the (layer_idx)th LRNN layer
        
        Args:
            layer_idx (int): The 0-based index of the target LRNNLayer.
        
        Returns:
            int: The number of output features (neurons) of the specified LRNNLayer.
        """
        layer_count = 0
        for mod in self.layers:
            if isinstance(mod, LRNNLayer): 
                if layer_count == layer_idx:
                    return mod.output_features 
                layer_count += 1
        raise ValueError(f"Target LRNNLayer index {layer_idx} not found.")


