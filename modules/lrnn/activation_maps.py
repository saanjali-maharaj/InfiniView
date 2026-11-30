"""
Utility function to visualize the activation maps of neurons in a LRNNLayer.
These functions are designed to work with image datasets.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize 

def generate_coordinate_grid(height, width, device='cpu'):
    """Generates a flattened grid of normalized coordinates [-1, 1]."""
    x_coords = torch.linspace(-1, 1, width, device=device)
    y_coords = torch.linspace(-1, 1, height, device=device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
    grid = torch.stack([xx.flatten(), yy.flatten()], dim=-1)
    return grid # Shape (height*width, 2)

def plot_activation_maps(model, image_height, image_width, neurons_per_layer_to_plot=9, device='cpu'):
    """
    Generates and plots activation maps for neurons in each LRNN_INR_Flex_Layer.
    """
    coords_grid = generate_coordinate_grid(image_height, image_width, device=device)
    model.to(device)
    model.eval()

    num_lrnn_layers = model.get_num_lrnn_layers()
    print(f"Model has {num_lrnn_layers} LRNN_FlexLayer(s).")

    if num_lrnn_layers == 0:
        print("No LRNN_FlexLayer found in the model.")
        return

    # Determine grid size for plotting (e.g., 3x3 for 9 neurons)
    grid_size = int(np.ceil(np.sqrt(neurons_per_layer_to_plot)))
    if grid_size * grid_size < neurons_per_layer_to_plot: # if 8 neurons, need 3x3
        grid_size_cols = grid_size
        grid_size_rows = grid_size
        if grid_size * (grid_size-1) >= neurons_per_layer_to_plot and grid_size > 1:
            grid_size_rows = grid_size -1 
        elif (grid_size-1) * grid_size >= neurons_per_layer_to_plot and grid_size > 1:
            grid_size_cols = grid_size -1

    actual_neurons_plotted = min(neurons_per_layer_to_plot, grid_size*grid_size)

    for layer_idx in range(num_lrnn_layers):
        num_neurons_in_layer = model.get_lrnn_layer_output_features(layer_idx)
        
        if num_neurons_in_layer < actual_neurons_plotted:         # Select neuron indices to plot
            selected_neuron_indices = list(range(num_neurons_in_layer))
            num_to_plot_this_layer = num_neurons_in_layer
            current_grid_rows = int(np.ceil(np.sqrt(num_to_plot_this_layer)))
            current_grid_cols = int(np.ceil(num_to_plot_this_layer / current_grid_rows ))

        else: # Select a spread of neurons if more are available
            selected_neuron_indices = np.linspace(0, num_neurons_in_layer - 1, actual_neurons_plotted, dtype=int).tolist()
            num_to_plot_this_layer = actual_neurons_plotted
            current_grid_rows = grid_size
            current_grid_cols = grid_size
            if grid_size * grid_size > actual_neurons_plotted: 
                 current_grid_cols = int(np.ceil(actual_neurons_plotted / float(current_grid_rows)))

        print(f"\nGenerating activations for LRNN Layer {layer_idx} (up to {num_to_plot_this_layer} neurons)...")
        print(f"  Selected neuron indices: {selected_neuron_indices}")

        activation_maps_flat = model.get_neuron_activation_maps(
            coords_grid.to(device),
            layer_idx,
            selected_neuron_indices
        )

        fig, axes = plt.subplots(current_grid_rows, current_grid_cols, figsize=(current_grid_cols * 2.5, current_grid_rows * 2.5))
        fig.suptitle(f'LRNN Layer {layer_idx} Neuron Activation Maps ({len(selected_neuron_indices)} neurons shown)', fontsize=16)
        axes = axes.flatten() 

        for i in range(len(selected_neuron_indices)):
            if i < len(axes):
                neuron_original_idx = selected_neuron_indices[i]
                act_map = activation_maps_flat[i].numpy().reshape(image_height, image_width)
                
                norm = Normalize(vmin=act_map.min(), vmax=act_map.max())
                
                im = axes[i].imshow(act_map, cmap='viridis', norm=norm)
                axes[i].set_title(f'Neuron {neuron_original_idx}')
                axes[i].axis('off')
                # fig.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04) # Optional colorbar per subplot

        for j in range(len(selected_neuron_indices), len(axes)):
            axes[j].axis('off')

        plt.tight_layout(rect=[0, 0, 1, 0.96]) 
        plt.show()

if __name__ == '__main__':

    model = LRNN_Flex(n_inputs=2, n_outputs=3, n_layers=2, ranks=[128,128], dbar=16, depth=1, height=1)
    model.load_state_dict(torch.load('model.pth'))
    
    IMG_HEIGHT = 256
    IMG_WIDTH = 256
    NEURONS_TO_PLOT = 9 # Plot on 3x3 grid
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {DEVICE}")

    plot_activation_maps(model, IMG_HEIGHT, IMG_WIDTH, NEURONS_TO_PLOT, device=DEVICE)

    print("Visualization script finished.")