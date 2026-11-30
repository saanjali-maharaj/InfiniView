from .lrnn import LRNN
from .lrnn_layer import LRNNLayer
from .block_diagonal_layer import BlockDiagonalLayer
from . import utils_differential_operators as diff_ops 
from .activation_maps import plot_activation_maps

__all__ = ['LRNN', 'LRNNLayer', 'BlockDiagonalLayer', 'diff_ops', 'plot_activation_maps'] 

__version__ = "0.9.0"
__author__ = "Anonymous"