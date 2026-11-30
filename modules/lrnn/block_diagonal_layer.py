"""
BlockDiagonalLayer defines the linear layer of num_networks decoupled MLPs using a block diagonal weight matrix
and applies the user-defined activation function.

"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import numpy as np

from typing import Optional

class BlockDiagonalLayer(nn.Module):
    """
    A custom layer for decoupled MLPs using a block diagonal weight matrix.
        
    This layer is designed to work with multiple independent neural networks, where each network has 
    the same topology but different weights and biases and each network operates on different views/projections 
    of the data. The linear transformation is performed using a block diagonal weight matrix and a user-defined 
    activation function is applied to the output.
        
    Args:
        num_networks (int): Number of independent neural networks
        input_features_per_network (int): Number of input features per network 
        output_features_per_network (int): Number of output features per network 
        activation (nn.Module): Pre-instantiated activation module.
        bias_flag (bool): Whether to include a bias term.
        inr_mode (bool): If True, uses INR style initialization.
            Otherwise use Kaiming uniform (similar to PyTorch's nn.Linear default).
        omega (Optional[float]): Frequency factor, used for INR style initialization.

    Attributes:
        num_networks (int): Number of independent networks
        input_features_per_network (int): Number of input features per network
        output_features_per_network (int): Number of output features per network
        activation (nn.Module): Activation function to be applied after the linear transformation
        bias_flag (bool): Whether to include a bias term
        init_method (str): Initialization method used for weights and biases (either 'siren_hidden' or 'kaiming_uniform').
        omega (Optional[float]): Frequency factor, used for INR style initialization.
        weight (nn.Parameter): Block diagonal weight matrix stored as (d, n1, n2) tensor
        bias (Optional[nn.Parameter]): Matrix of bias vectors stored as (d, n2) tensor if bias_flag is True, otherwise None.
        
     Raises:
        ValueError: If the activation function is not provided or if omega is not provided in INR mode.
    """

    def __init__(
        self,
        num_networks: int,
        input_features_per_network: int,
        output_features_per_network: int,
        activation: nn.Module,
        bias_flag: bool = True,
        inr_mode: bool = True,
        omega: Optional[float] = 30.0,
    ):
        super().__init__()

        if activation is None:
            raise ValueError("Activation function must be provided.")

        self.num_networks = num_networks
        self.input_features_per_network = input_features_per_network
        self.output_features_per_network = output_features_per_network
        self.activation = activation
        self.bias_flag = bias_flag

        # Check if input_features_per_network or output_features_per_network is 1 to optimize the forward pass
        self._input_features_per_network_is_one = self.input_features_per_network == 1
        self._output_features_per_network_is_one = self.output_features_per_network == 1

        self.weight = nn.Parameter(torch.empty(num_networks, input_features_per_network, output_features_per_network))  # Rank-3 tensor for weights of all blocks

        if self.bias_flag:  # Bias vector all blocks stored as (num_networks, output_features_per_network) tensor
            self.bias = nn.Parameter(torch.empty(num_networks, output_features_per_network))
        else:
            self.register_parameter("bias", None)

        if inr_mode: 
            if omega is None:
                raise ValueError("omega must be provided for INR style initialization.")
            self.omega = omega
            self.init_method = "siren_hidden"
        else:
            self.omega = None
            self.init_method = "kaiming_uniform"
        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the BlockDiagonalLayer.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_networks * input_features_per_network)
            
        Returns:
            output (torch.Tensor): Output tensor of shape (batch_size, num_networks * output_features_per_network)
        """
        
        batch_size = x.shape[0]
        if x.shape[1] != self.num_networks * self.input_features_per_network:
            raise ValueError(f"Input flat dimension mismatch. Expected {self.num_networks * self.input_features_per_network}, got {x.shape[1]}")

        x_reshaped = x.view(batch_size, self.num_networks, self.input_features_per_network)

        if self._input_features_per_network_is_one:                    # input_features_per_network = 1 (e.g., first layer: 1 -> 5)
            output = x_reshaped * self.weight.squeeze(1).unsqueeze(0)  # x_reshaped: (batch_size, num_networks, 1) 
                                                                       # Reshape self.weight: (num_networks, 1, output_features_per_network) 
                                                                       # to (num_networks, output_features_per_network) output: (batch_size, num_networks, output_features_per_network)
        elif self._output_features_per_network_is_one:                 # output_features_network = 1 (e.g., final layer: 5 -> 1), and input_features_per_network is not 1
            output = torch.sum(x_reshaped * self.weight.squeeze(2).unsqueeze(0), dim=2, keepdim=True) # x_reshaped: (batch_size, num_networks, input_features_per_network) 
                                                                       # Reshape self.weight: (num_networks, input_features_per_network, 1)
                                                                       # to (num_networks, input_features_per_network) output: (batch_size, num_networks, 1)
        else:
            output = torch.einsum("bdi, dij -> bdj", x_reshaped, self.weight)

        if self.bias_flag and self.bias is not None:
            output = output + self.bias.unsqueeze(0)   # (1, num_networks, output_features_per_network)

        output = output.reshape(batch_size, -1)        # Reshape output to (batch_size, num_networks * output_features_per_network) before activation
        output = self.activation(output)
        return output

    def reset_parameters(self):
        """
        Initialize the weights and biases of the layer.
        The weights are initialized using the specified method (either siren_hidden or kaiming_uniform).
        The biases are initialized to zero if bias_flag is True.
        """
        with torch.no_grad():  
            if self.init_method == "siren_hidden":
                _bound = np.sqrt(6.0 / self.input_features_per_network) / self.omega
                self.weight.uniform_(-_bound, _bound)
            elif self.init_method == "kaiming_uniform":
                _bound = 1.0 / np.sqrt(self.input_features_per_network)
                self.weight.uniform_(-_bound, _bound)
            else:
                raise ValueError(f"Unknown init_method: {self.init_method}")

            if self.bias_flag:  
                _bound = 1.0 / np.sqrt(self.input_features_per_network)
                self.bias.uniform_(-_bound, _bound)

    def extra_repr(self):
        activation_name = str(self.activation)
        return (
            f"d={self.num_networks}, input_features_per_network={self.input_features_per_network}," 
            f"output_features_per_network={self.output_features_per_network}, init={self.init_method},"
            f"activation={activation_name}, bias={self.bias_flag}, omega={self.omega}"
        )

if __name__ == "__main__":
    print("***Testing BlockDiagonalLayer***")
    # Basic tests to check the functionality of the BlockDiagonal_Layer
    
    import sys
    import os
    from modules.lrnn.local_activations import create_activation_module

    batch_size = 4
    d_blocks = 5               # Number of networks or blocks
    n1_features_per_block = 3  # Input features per block
    n2_features_per_block = 8  # Output features per block

    total_input_features = d_blocks * n1_features_per_block
    total_output_features = d_blocks * n2_features_per_block

    dummy_input_flat = torch.randn(batch_size, total_input_features)
    dummy_input_3d = torch.randn(batch_size, d_blocks, n1_features_per_block)

    activation_specs_to_test = [
        ("siren", {"omega_for_custom_activ": 30.0}),
        ("relu", {}),
        ("none", {}),
        (nn.Tanh(), {}),
    ]

    for act_spec_item in activation_specs_to_test:
        act_spec, act_params = act_spec_item

        test_name = (
            str(act_spec) if isinstance(act_spec, str) else act_spec.__class__.__name__
        )
        print(f"\n  Testing Activation: {test_name}")

        try:
            activation_module_instance = create_activation_module(act_spec, **act_params)

            layer = BlockDiagonalLayer(
                num_networks=d_blocks,
                input_features_per_network=n1_features_per_block,
                output_features_per_network=n2_features_per_block,
                omega=25.0,
                activation=activation_module_instance,
                bias_flag=True,
            )
            print(f"    Layer instantiated: {layer}")

            # Test with flat input
            print("    Testing with flat input...")
            output_flat = layer(dummy_input_flat)
            assert output_flat.shape == (
                batch_size,
                total_output_features,
            ), f"Flat input: Output shape mismatch. Expected {(batch_size, total_output_features)}, got {output_flat.shape}"
            print(f"    Flat input: PASSED. Output shape: {output_flat.shape}")

            # Test backward pass (check gradient)
            output_flat.sum().backward()
            assert (
                layer.weight.grad is not None
            ), "Backward pass: Gradients not computed for weights."
            print("    Backward pass: PASSED.")
            layer.zero_grad()

        except Exception as e:
            print(f"    Test for '{test_name}': FAILED. Error: {e}")
            import traceback

            traceback.print_exc()

    # Test with bias_flag = False
    print(f"\n***Testing with bias_flag = False***")
    try:
        activation_module_instance = create_activation_module("relu")
        layer_no_bias = BlockDiagonalLayer(
            num_networks=d_blocks,
            input_features_per_network=n1_features_per_block,
            output_features_per_network=n2_features_per_block,
            activation=activation_module_instance,
            bias_flag=False,
        )
        print(f"    Layer no_bias instantiated: {layer_no_bias}")
        output = layer_no_bias(dummy_input_flat)
        assert output.shape == (batch_size, total_output_features)
        print(f"    No bias test: PASSED. Output shape: {output.shape}")
    except Exception as e:
        print(f"    Test for no_bias: FAILED. Error: {e}")
        import traceback

        traceback.print_exc()

    print("\n***BlockDiagonalLayer tests completed***")