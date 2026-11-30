# Library of local activation functions for general learning tasks and 
# custom activations for learning implicit neural representations
# This module provides a factory function to create activation modules
# based on string names, callable functions, or pre-initialized nn.Module instances.
# It includes custom activations like SIREN, SPDER, and others.
# The custom activations are designed to work with a frequency parameter omega,
# which can be specified when creating the activation module.
#

import torch
import torch.nn as nn

from typing import Union, Callable, Optional

def create_activation_module(
    activation_spec: Union[str, Callable, nn.Module], 
    omega_for_custom_activ: Optional[float] = 30.0
    ) -> nn.Module:
    """
    Create an activation module instance.

    Prioritizes direct use of torch.nn activations if specified by string.
    Falls back to custom modules for 'siren', 'spder_abs', 'spder_arctan'.
    Wraps callables in CustomTorchActivation. Returns pre-instantiated nn.Modules directly.

    Args:
        activation_spec (Union[str, Callable, nn.Module]): This argument take the following forms:
            - str: 'relu', 'tanh', 'sigmoid', 'leakyrelu', 'elu', 'gelu', siren', 'spder_abs', 
            'spder_arctan', 'identity', 'none'. Standard PyTorch names are case-insensitive.
            - Callable:  A function like lambda x: torch.tanh(x).
            - nn.Module: A pre-initialized activation module.
        omega_for_custom_activ (Optional[float]): Omega value to be used if the activation is one of the 
            custom types that require it (e.g., 'siren', 'spder_abs', 'spder_arctan').
            Ignored for standard PyTorch activations or if the custom activation doesn't use omega.
            
    Returns:
        nn.Module: An instance of an activation module.
    """
    
    if isinstance(activation_spec, nn.Module):
        return activation_spec  # User provided an instance
    if callable(activation_spec): # Includes lambdas
        return CustomTorchActivation(activation_spec)
    if not isinstance(activation_spec, str):
        raise ValueError(f"activation_spec must be a string, callable, or nn.Module, got {type(activation_spec)}")

    act_type_str = activation_spec.lower()

    # Handle custom activations that require omega or specific logic
    if act_type_str == 'siren':
        assert omega_for_custom_activ is not None, \
            "omega_for_custom_activ must be specified for 'siren' activation."
        return SineActivation(omega=omega_for_custom_activ)
    elif act_type_str == 'spder_abs':
        assert omega_for_custom_activ is not None, \
            "omega_for_custom_activ must be specified for 'spder_abs' activation."
        return SpderAbsActivation(omega=omega_for_custom_activ)
    elif act_type_str == 'spder_arctan':
        assert omega_for_custom_activ is not None, \
            "omega_for_custom_activ must be specified for 'spder_arctan' activation."
        return SpderArctanActivation(omega=omega_for_custom_activ)
    elif act_type_str == 'none': # Explicit 'none' can be treated as identity
        return nn.Identity()

    # Check if the user specified a standard PyTorch activation
    # Map common lowercase names to their torch.nn class names
    pytorch_activations_map = {
        'relu': nn.ReLU,
        'tanh': nn.Tanh,
        'sigmoid': nn.Sigmoid,
        'leakyrelu': nn.LeakyReLU, # Uses default negative_slope=0.01
        'elu': nn.ELU,             # Uses default alpha=1.0
        'gelu': nn.GELU,           # Uses default approximate='none' (exact GELU)
        'silu': nn.SiLU,           # Swish
        'identity': nn.Identity,
        'softplus': nn.Softplus,
    }

    if act_type_str in pytorch_activations_map:
        activation_class = pytorch_activations_map[act_type_str]
        # For parameterized activations like LeakyReLU use defaults.
        return activation_class()
    
    raise ValueError(
        f"Unknown or unsupported activation_spec: '{activation_spec}'. "
        f"Supported strings include {list(pytorch_activations_map.keys())}, "
        f"'siren', 'spder_abs', 'spder_arctan', 'none'. "
        f"You can also provide a callable or an nn.Module instance."
    )

class SineActivation(nn.Module):
    """
    SIREN sinusoidal activation function with a frequency parameter omega
    """
    def __init__(self, omega=30.0):
        super().__init__()
        self.omega = omega
    def forward(self, x):
        return torch.sin(self.omega * x)

class SpderAbsActivation(nn.Module):
    """
    SPDER activation function with |x| damping and a frequency parameter omega
    """
    def __init__(self, omega=30.0):
        super().__init__()
        self.omega = omega
        self.register_buffer('eps', torch.tensor(1e-6))
    def forward(self, x):
        scaled_x = self.omega * x
        return torch.sin(scaled_x) * torch.sqrt(torch.maximum(torch.abs(scaled_x), self.eps))

class SpderArctanActivation(nn.Module):
    """
    SPDER activation function with arctan(x) damping and a frequency parameter omega
    """
    def __init__(self, omega=30.0):
        super().__init__()
        self.omega = omega
    def forward(self, x):
        scaled_x = self.omega * x
        return torch.sin(scaled_x) * torch.arctan(scaled_x)

class CustomTorchActivation(nn.Module):
    """
    A wrapper for custom activation functions that are callable
    (e.g., lambda functions or user-defined functions).
    """
    def __init__(self, activation_fn):
        super().__init__()
        if not callable(activation_fn):
            raise ValueError("activation_fn must be a callable (e.g., a lambda or function)")
        self.activation_fn = activation_fn
    def forward(self, x):
        return self.activation_fn(x)
    
if __name__ == "__main__":
    print("Testing Activation Implementations and Factory")

    dummy_input_tensor = torch.randn(5, 10) * 2.0 # Batch of 5, 10 features each

    # Test direct instantiation of custom nn.Module activations
    print("\n1. Direct Custom Module Instantiation Tests:")
    custom_modules_to_test = {
        "SineActivation": SineActivation(omega=10.0),
        "SpderAbsActivation": SpderAbsActivation(omega=15.0),
        "SpderArctanActivation": SpderArctanActivation(omega=20.0)
    }
    for name, module_instance in custom_modules_to_test.items():
        try:
            output = module_instance(dummy_input_tensor)
            print(f"  {name}: PASSED. Output shape: {output.shape}")
            assert output.shape == dummy_input_tensor.shape
        except Exception as e:
            print(f"  {name}: FAILED. Error: {e}")

    # Test create_activation_module factory
    print("\n2. Factory (create_activation_module) Tests:")
    
    # Test cases for the factory: (spec, expected_type_substring, use_omega, expected_omega_if_applicable)
    factory_test_cases = [
        ("relu", "ReLU", False, None),
        ("tanh", "Tanh", False, None),
        ("identity", "Identity", False, None),
        ("siren", "SineActivation", True, 25.0),
        ("spder_abs", "SpderAbsActivation", True, 25.0),
        ("spder_arctan", "SpderArctanActivation", True, 25.0),
        (lambda x: x * x, "CustomTorchActivation", False, None), # User-defined callable
        (nn.Softplus(), "Softplus", False, None), # User-defined nn.Module instance
    ]

    for spec, type_substr, use_omega, expected_omega in factory_test_cases:
        test_name = str(spec) if isinstance(spec, str) else spec.__class__.__name__
        if callable(spec) and not isinstance(spec, nn.Module):
            test_name = "lambda_function"
        
        print(f"  Testing spec: {test_name}")
        try:
            omega_to_pass = expected_omega if use_omega else 30.0 # Default if not used
            module_instance = create_activation_module(spec, omega_for_custom_activ=omega_to_pass)
            
            assert type_substr in str(type(module_instance)), \
                   f"Expected type containing '{type_substr}', got '{type(module_instance)}'"
            print(f"    Type check: PASSED ({type(module_instance)})")

            if hasattr(module_instance, 'omega') and use_omega:
                assert module_instance.omega == expected_omega, \
                       f"Expected omega={expected_omega}, got {module_instance.omega}"
                print(f"    Omega check: PASSED (omega={module_instance.omega})")

            output = module_instance(dummy_input_tensor)
            assert output.shape == dummy_input_tensor.shape, \
                   f"Output shape mismatch. Expected {dummy_input_tensor.shape}, got {output.shape}"
            print(f"    Forward pass: PASSED. Output shape: {output.shape}")

        except Exception as e:
            print(f"    Test for '{test_name}': FAILED. Error: {e}")
            import traceback
            traceback.print_exc()

    # Test factory with an invalid string
    print("\n  Testing factory with invalid string:")
    try:
        create_activation_module("this_is_not_an_activation", 30.0)
        print("    Invalid string test: FAILED (ValueError not raised)")
    except ValueError as e:
        print(f"    Invalid string test: PASSED (Correctly raised ValueError: {e})")
    except Exception as e:
        print(f"    Invalid string test: FAILED (Unexpected error: {e})")

    print("\n    Activation tests completed ")

