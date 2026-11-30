import torch
import torch.nn as nn
from torch.func import functional_call, jacfwd, hessian, vmap

import functools
from typing import Any, Dict, Callable

__all__ = [
    'func_model_vec_unbatched',
    'create_vmap_model_evaluator',
    'func_model_scalar_unbatched',
    'compute_jacobian_unbatched',
    'create_vmap_jacobian_evaluator',
    'compute_divergence_unbatched',
    'create_vmap_divergence_evaluator',
    'compute_laplacian_unbatched',
    'create_vmap_laplacian_evaluator',
]

def func_model_vec_unbatched(
    model: nn.Module, 
    param_buffer_dict: Dict[str, torch.Tensor],
    x_sample: torch.Tensor, 
    *model_args: Any, 
    **model_kwargs: Any
    ) -> torch.Tensor:
    """
    Evaluate a PyTorch model on a single input sample using functional_call.
    
    This function evaluates a PyTorch model on a single, unbatched input sample with its parameters 
    and buffers (states) provided separately using torch.func.functional_call. This function is useful 
    for computing differential operators like gradients, Jacobians, and Hessians using forward mode 
    automatic differentiation.
    
    Using vmap, this function can be parallelized over a batch of inputs, which is useful when the 
    original model's forward method is not straightforward to vectorize; see create_vmap_model_evaluator().

    Args:
        model (nn.Module): The PyTorch module instance to be called functionally.
        param_buffer_dict (Dict[str, torch.Tensor]): A dictionary mapping parameter and buffer names to 
            their tensor values. This typically comes from merging dict(model.named_parameters()) 
            and dict(model.named_buffers()).
        x_sample (torch.Tensor): A single, unbatched input sample tensor (e.g., shape (d_in,)).
        *model_args: Additional arguments to be passed to the model's forward method after x_batched.
        **model_kwargs: Additional keyword arguments to be passed to the module's forward method.

    Returns:
        torch.Tensor: The model output at x_sample, with shape (d_out,) or scalar.
    """
    x_batched = x_sample.unsqueeze(0)  # (d_in,) -> (1, d_in,)

    forward_args = (x_batched,) + model_args # assume that x_batched is the first arg

    output_batched = functional_call(model, param_buffer_dict, args=forward_args, kwargs=model_kwargs)

    return output_batched.squeeze(0) # output_batched (1, d_out,) -> output_unbatched (d_out,)
                                     # output_batched (1,) -> output_unbatched scalar

def create_vmap_model_evaluator(
    *fixed_model_args: Any, 
    **fixed_model_kwargs: Any
    ) -> Callable:
    """
    Create a vmapped version of func_model_vec_unbatched that can evaluate a batch of inputs.
    
    This utility is useful when the forward method of the model is not straightforward to vectorize.
    The returned function takes (model, param_buffer_dict, x_batch) and any additional runtime 
    model_args/kwargs not fixed at creation.

    Args:
        *fixed_model_args: Positional arguments for the model's forward pass (after x) that are fixed 
            for all calls to the returned vmapped function.
        **fixed_model_kwargs: Keyword arguments for the model's forward pass that are fixed for all calls.

    Returns:
        Callable: A vmapped function with the calling sequence 
            vmapped_eval(model, param_buffer_dict, x_batch, *runtime_model_args, **runtime_model_kwargs)`
            where x_batch is (B, d_in) and output is (B, d_out).
    """
    # Partial function for func_model_vec_unbatched with fixed args/kwargs
    # with calling sequence (model, param_buffer_dict, x_sample, *runtime_args, **runtime_kwargs)
    base_func = functools.partial(func_model_vec_unbatched, *fixed_model_args, **fixed_model_kwargs)

    # vmap only over x_sample (arg index 2), with everything else frozen. 
    # Change this if there are additional arguments that needs to be vectorized.
    return vmap(base_func, in_dims=(None, None, 0), out_dims=0, randomness='error')

def func_model_scalar_unbatched(
    model: nn.Module, 
    param_buffer_dict: Dict[str, torch.Tensor], 
    x_sample: torch.Tensor, 
    output_index: int = 0, 
    *model_args: Any, 
    **model_kwargs: Any
    ) -> torch.Tensor:
    """
    This function uses func_model_vec_unbatched() to evaluate a PyTorch model on a single, 
    unbatched input sample and ensures the output is a scalar. If the model produces a vector 
    output, this function selects a specific component using output_index to make it scalar. 
    
    This helper function is necessary for torch.func.grad and torch.func.hessian, which require 
    the differentiated function to return a scalar.

    Args:
        model (nn.Module): The PyTorch module instance.
        param_buffer_dict (Dict[str, torch.Tensor]): Dictionary of parameters and buffers for the functional call.
        x_sample (torch.Tensor): A single, unbatched input.
        output_index (int, optional): If the model's output for a single sample is a vector, this index
            specifies which element of the vector to return as the scalar output.Defaults to 0. Ignored if the output is already scalar.
        *model_args: Additional arguments for f_model_stateless_unbatched.
        **model_kwargs: Additional keyword arguments for f_model_stateless_unbatched.

    Returns:
        torch.Tensor: A scalar representing the selected model output.
    """
    
    output_vector = func_model_vec_unbatched(model, param_buffer_dict, x_sample, *model_args, **model_kwargs)

    if output_vector.ndim == 0:
        return output_vector
    if output_vector.numel() == 1:
        return output_vector.squeeze() # If 1-element tensor squeeze to make it 0-dim

    if not (0 <= output_index < output_vector.shape[0]):
        raise ValueError(f"output_index {output_index} is out of bounds for output_vector with "
                         f"shape {output_vector.shape}.")
    return output_vector[output_index]

def compute_jacobian_unbatched(
    model: nn.Module, 
    param_buffer_dict: Dict[str, torch.Tensor], 
    x_sample: torch.Tensor, 
    *model_args: Any, 
    **model_kwargs: Any
    ) -> torch.Tensor:
    """
    Compute the Jacobian of the model's output with respect to a single input sample x_sample 
    using torch.functional_call and torch.func.jacfwd. 
    
    The Jacobian matrix J will have shape (d_out, d_in), where d_out is the
    dimensionality of the model's output for a single sample, and d_in is the
    dimensionality of x_sample. Each element J_ij is d(output_i)/d(x_sample_j).
    
    The vmapped version of this function for batched evaluations can be found in create_vmap_jacobian_evaluator().

    Args:
        model (nn.Module): The PyTorch module instance.
        param_buffer_dict (Dict[str, torch.Tensor]): Dictionary of parameters and buffers for the functional call.
        x_sample (torch.Tensor): A single, unbatched input sample tensor (e.g., shape (d_in,)).
        *model_args: Additional positional arguments for f_model_stateless_unbatched.
        **model_kwargs: Additional keyword arguments for f_model_stateless_unbatched.

    Returns:
        torch.Tensor: The Jacobian matrix of shape (d_out, d_in).
    """    
    # Use partial to to convert func_model_vec_unbatched to 
    # func_to_differentiate(model, param_buffer_dict, x_sample) with "fixed" model_args, model_kwargs
    func_to_differentiate = functools.partial(func_model_vec_unbatched, *model_args, **model_kwargs)

    # The arguments to func_to_differentiate are: arg0: model, arg1: param_buffer_dict,
    # arg2: x_sample. We differentiate wrt x_sample by setting argnums=2 in call to jacfwd
    return jacfwd(func_to_differentiate, argnums=2)(model, param_buffer_dict, x_sample)

def create_vmap_jacobian_evaluator(
    *fixed_model_args: Any, 
    **fixed_model_kwargs: Any
    ) -> Callable:
    """
    Create a vmapped version of compute_jacobian_unbatched to compute Jacobians over a batch of inputs.

    Args:
        *fixed_model_args: Positional arguments for the model's forward pass (after x) that are fixed 
            for all calls to the returned vmapped function.
        **fixed_model_kwargs: Keyword arguments for the model's forward pass that are fixed for all calls.

    Returns:
        Callable: A vmapped function with the calling sequence 
            vmapped_jac(model, param_buffer_dict, x_batch, *runtime_model_args, **runtime_model_kwargs)`
            where x_batch is (B, d_in) and output is (B, d_out, d_in).    
    """
    base_func = functools.partial(compute_jacobian_unbatched, *fixed_model_args, **fixed_model_kwargs)
    return vmap(base_func, in_dims=(None, None, 0), out_dims=0, randomness='error')

def compute_divergence_unbatched(
    model: nn.Module, 
    param_buffer_dict: Dict[str, torch.Tensor], 
    x_sample: torch.Tensor, 
    model_n_inputs: int, 
    model_n_outputs: int, 
    *model_args: Any, 
    **model_kwargs: Any
    ) -> torch.Tensor:
    """
    Compute divergence of a vector field F: R^n -> R^n, as Trace(Jacobian(F)) for a single sample.
    model_n_input must match model_n_outputs.
    
    The vmapped version of this function for batched evaluations can be found in create_vmap_divergence_evaluator().

    Args:
        model (nn.Module): The PyTorch module instance.
        param_buffer_dict (Dict[str, torch.Tensor]): Dictionary of parameters and buffers for the functional call.
        x_sample (torch.Tensor): A single, unbatched input sample tensor (e.g., shape (d_in,)).
        model_n_inputs (int): The dimensionality of the input space (d_in).
        model_n_outputs (int): The dimensionality of the output space (d_out). Must equal model_n_inputs.
        *model_args: Additional positional arguments for compute_jacobian_wrt_x_single.
        **model_kwargs: Additional keyword arguments for compute_jacobian_wrt_x_single.

    Returns:
        torch.Tensor: A scalar tensor representing the divergence.
    """
    
    if model_n_inputs != model_n_outputs:
        raise ValueError(f"Divergence requires model_n_inputs ({model_n_inputs}) "
                         f"to be equal to model_n_outputs ({model_n_outputs}).")

    jacobian_F = compute_jacobian_unbatched(model, param_buffer_dict, x_sample, *model_args, **model_kwargs)

    return torch.trace(jacobian_F)  # div(F) = Tr(J_F)

def create_vmap_divergence_evaluator(
    model_n_inputs: int, 
    model_n_outputs: int, 
    *fixed_model_args: Any, 
    **fixed_model_kwargs: Any
    ) -> Callable:
    """    
    Create a vmapped version of compute_divergence_unbatched to compute Divergence over a batch of inputs.

    Args:
        model_n_inputs (int): Dimensionality of input space.
        model_n_outputs (int): Dimensionality of output space.
        *fixed_model_args: Positional arguments for the model's forward pass (after x) that are fixed for all 
            calls to the returned vmapped function.
        **fixed_model_kwargs: Keyword arguments for the model's forward pass that are fixed for all calls.

    Returns:
        Callable: A vmapped function with the calling sequence 
            vmapped_div(model, param_buffer_dict, x_batch, *runtime_model_args, **runtime_model_kwargs)
            where x_batch is (B, d_in), Output shape: (B,).
    """
    # Use partial to fix n_in, n_out, *fixed_model_args, **fixed_model_kwargs
    base_func = functools.partial(compute_divergence_unbatched, model_n_inputs=model_n_inputs, 
                                  model_n_outputs=model_n_outputs, *fixed_model_args, **fixed_model_kwargs)
    
    # vmap over x_sample (arg index 2 for base_func)
    return vmap(base_func, in_dims=(None, None, 0), out_dims=0, randomness='error')

def compute_laplacian_unbatched(
    model: nn.Module, 
    param_buffer_dict: Dict[str, torch.Tensor], 
    x_sample: torch.Tensor, 
    output_idx: int = 0, 
    *model_args: Any, 
    **model_kwargs: Any
    ) -> torch.Tensor:
    """
    Compute the Laplacian of a scalar output f(x) of the model with respect to a single input sample x_sample.

    The Laplacian is defined as Tr(Hessian(s(x))), where s(x) is a scalar field.
    If the model's output is a vector, output_idx_for_laplacian selects
    which component is treated as s(x).
    
    The vmapped version of this function for batched evaluations can be found in create_vmap_laplacian_evaluator().

    Args:
        module (nn.Module): The PyTorch module instance.
        param_buffer_dict (Dict[str, torch.Tensor]):  Dictionary of parameters and buffers for the functional call.
        x_sample (torch.Tensor): A single, unbatched input sample tensor (e.g., shape (d_in,)).
        output_idx (int, optional): If the model's output for a single sample is a vector, this index
            specifies which element of the vector to return as the scalar output.
            Defaults to 0. Ignored if the output is already scalar.
        *model_args: Additional positional arguments for f_model_scalar_output.
        **model_kwargs: Additional keyword arguments for f_model_scalar_output.

    Returns:
        torch.Tensor: A scalar tensor representing the Laplacian.
    """
    
    # Wrap with partial to fix model_args and model_kwargs
    func_for_hessian_eval = functools.partial(func_model_scalar_unbatched, 
                                              output_index=output_idx, 
                                              *model_args, **model_kwargs)
    
    # The calling sequence of the function we are differentiating is:
    # func_for_hessian_eval(model, param_buffer_dict, x_sample). Set argnums=2 to target x_sample.
    hessian_s_x = hessian(func_for_hessian_eval, argnums=2)(model, param_buffer_dict, x_sample)

    # Laplacian is the trace of the Hessian matrix.
    return torch.trace(hessian_s_x) # Laplacian(f) = Tr(Hessian(f))

def create_vmap_laplacian_evaluator(
    output_idx: int = 0, 
    *fixed_model_args: Any, 
    **fixed_model_kwargs: Any
    ) -> Callable:
    """
    Create a vmapped version of compute_laplacian_unbatched to compute Laplacians over a batch of inputs.

    Args:
        output_idx_for_laplacian (int): Index for scalar output selection.
        *fixed_model_args: Positional arguments for the model's forward pass (after x) that are fixed 
            for all calls to the returned vmapped function.
        **fixed_model_kwargs: Keyword arguments for the model's forward pass that are fixed for all calls.

    Returns:
        Callable: A vmapped function with the calling sequence 
            vmapped_laplacian(model, param_buffer_dict, x_batch, *runtime_model_args, **runtime_model_kwargs)
            where x_batch is (B, d_in), Output shape: (B,).
    """
    # Use partial to fix out_idx, *fixed_model_args, **fixed_model_kwargs
    base_func = functools.partial(compute_laplacian_unbatched, output_idx=output_idx, 
                                  *fixed_model_args, **fixed_model_kwargs)
    
    # vmap over x_sample (arg index 2 for base_func)
    return vmap(base_func, in_dims=(None, None, 0), out_dims=0, randomness='error')


if __name__ == '__main__':

    class SimpleModel(nn.Module):
        def __init__(self, in_features, out_features, hidden_features=10):
            super().__init__()
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = nn.Tanh()
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.in_features = in_features
            self.out_features = out_features
            self.register_buffer('my_buffer', torch.tensor(1.0))

        def forward(self, x, scale_output=1.0, add_offset=0.0): # Added another example kwarg
            x = self.fc1(x)
            x = self.act(x)
            x = self.fc2(x)
            return (x * scale_output * self.my_buffer) + add_offset

    BATCH_SIZE = 10
    d_in = 3
    d_out_scalar = 1
    d_out_vector = d_in # For divergence test

    # Models
    model_s = SimpleModel(d_in, d_out_scalar) # Scalar output
    model_s.eval()
    model_v = SimpleModel(d_in, d_out_vector) # Vector output
    model_v.eval()

    # Prepare state dictionaries (parameters + buffers)
    state_s = {**dict(model_s.named_parameters()), **dict(model_s.named_buffers())}
    state_v = {**dict(model_v.named_parameters()), **dict(model_v.named_buffers())}
    # For testing derivatives, ensure params require grad if we were to differentiate wrt them
    # For input derivatives, this is not strictly necessary for the state_ dicts, but good practice
    # if these dicts might be used in other contexts.
    # For now, let's assume they are detached for pure input derivative computation.
    state_s_detached = {k: v.detach().clone() for k, v in state_s.items()}
    state_v_detached = {k: v.detach().clone() for k, v in state_v.items()}

    x_batch_test = torch.randn(BATCH_SIZE, d_in)

    # Fixed model arguments for this test run
    fixed_fwd_args = () # No fixed positional args beyond x
    fixed_fwd_kwargs = {'scale_output': 2.0} # scale_output is fixed for these vmapped funcs

    print("--- Testing VMAPPED Model Evaluator ---")
    vmap_eval = create_vmapped_model_evaluator(*fixed_fwd_args, **fixed_fwd_kwargs)
    # Example of passing a runtime kwarg
    batch_output_s = vmap_eval(model_s, state_s_detached, x_batch_test, add_offset=0.1)
    print(f"Vmapped model_s output shape: {batch_output_s.shape}") # Expected (B, d_out_scalar)
    assert batch_output_s.shape == (BATCH_SIZE, d_out_scalar)

    batch_output_v = vmap_eval(model_v, state_v_detached, x_batch_test, add_offset=0.2)
    print(f"Vmapped model_v output shape: {batch_output_v.shape}") # Expected (B, d_out_vector)
    assert batch_output_v.shape == (BATCH_SIZE, d_out_vector)


    print("\n--- Testing VMAPPED Jacobian Computer ---")
    vmap_jac = create_vmapped_jacobian_evaluator(*fixed_fwd_args, **fixed_fwd_kwargs)
    batch_jacobians = vmap_jac(model_v, state_v_detached, x_batch_test, add_offset=0.3) # Can pass runtime kwargs
    print(f"Vmapped Jacobians shape: {batch_jacobians.shape}") # Expected (B, d_out_vector, d_in)
    assert batch_jacobians.shape == (BATCH_SIZE, d_out_vector, d_in)


    print("\n--- Testing VMAPPED Divergence Computer ---")
    if d_in == d_out_vector:
        vmap_div = create_vmapped_divergence_evaluator(model_n_inputs=d_in, model_n_outputs=d_out_vector, 
                                                       *fixed_fwd_args, **fixed_fwd_kwargs)
        batch_divergences = vmap_div(model_v, state_v_detached, x_batch_test, add_offset=0.4)
        print(f"Vmapped Divergences shape: {batch_divergences.shape}") # Expected (B,)
        assert batch_divergences.shape == (BATCH_SIZE,)
    else:
        print("Skipping vmapped divergence test as d_in != d_out_vector.")


    print("\n--- Testing VMAPPED Laplacian Computer ---")
    vmap_lap = create_vmapped_laplacian_evaluator(output_idx=0, *fixed_fwd_args, **fixed_fwd_kwargs)
    batch_laplacians = vmap_lap(model_s, state_s_detached, x_batch_test, add_offset=0.5)
    print(f"Vmapped Laplacians shape: {batch_laplacians.shape}") # Expected (B,)
    assert batch_laplacians.shape == (BATCH_SIZE,)

    print("\nAll vmapped example tests passed (if assertions held).")