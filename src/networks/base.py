"""
Base PINN architecture for structural analysis.

Provides flexible neural network with:
- Configurable depth and width
- Multiple activation functions
- Fourier feature encoding (optional)
- Gradient computation for physics residuals
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional, Callable


class PINN(nn.Module):
    """
    Physics-Informed Neural Network base class.

    Args:
        input_dim: Input dimension (2 for 2D, 3 for 3D)
        output_dim: Output dimension (2 for displacement in 2D, 3 for 3D)
        hidden_layers: List of hidden layer sizes
        activation: Activation function ('tanh', 'sine', 'swish')
        fourier_features: Use Fourier feature encoding
        fourier_scale: Scale for Fourier features
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: List[int] = [64, 64, 64, 64],
        activation: str = 'tanh',
        fourier_features: bool = False,
        fourier_scale: float = 1.0,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fourier_features = fourier_features

        # Fourier feature encoding
        if fourier_features:
            self.fourier_dim = hidden_layers[0] // 2
            self.B = nn.Parameter(
                torch.randn(input_dim, self.fourier_dim) * fourier_scale,
                requires_grad=False
            )
            network_input_dim = 2 * self.fourier_dim
        else:
            network_input_dim = input_dim

        # Activation function
        self.activation = self._get_activation(activation)

        # Build network
        layers = []
        prev_dim = network_input_dim

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(self.activation)
            prev_dim = hidden_dim

        # Output layer (no activation)
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            'tanh': nn.Tanh(),
            'relu': nn.ReLU(),
            'gelu': nn.GELU(),
            'swish': nn.SiLU(),
            'sine': Sine(),
        }
        if name not in activations:
            raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")
        return activations[name]

    def _initialize_weights(self):
        """Xavier initialization for better convergence."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _fourier_encoding(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Fourier feature encoding."""
        x_proj = 2 * np.pi * x @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input coordinates (batch_size, input_dim)

        Returns:
            Network output (batch_size, output_dim)
        """
        if self.fourier_features:
            x = self._fourier_encoding(x)
        return self.network(x)

    def compute_gradients(
        self,
        x: torch.Tensor,
        output_idx: Optional[int] = None
    ) -> Tuple[torch.Tensor, ...]:
        """
        Compute first and second derivatives using automatic differentiation.

        For 2D with output_dim=2 (u_x, u_y):
        Returns: u, u_x, u_y, u_xx, u_yy, u_xy

        Args:
            x: Input coordinates (batch_size, input_dim)
            output_idx: If specified, compute gradients only for this output component

        Returns:
            Tuple of (output, first_derivatives, second_derivatives)
        """
        x = x.requires_grad_(True)
        u = self.forward(x)

        if output_idx is not None:
            u = u[:, output_idx:output_idx+1]

        # First derivatives
        grads_1 = []
        for i in range(u.shape[1]):
            grad = torch.autograd.grad(
                u[:, i].sum(),
                x,
                create_graph=True,
                retain_graph=True
            )[0]
            grads_1.append(grad)

        # Second derivatives
        grads_2 = []
        for grad in grads_1:
            for j in range(x.shape[1]):
                grad_2 = torch.autograd.grad(
                    grad[:, j].sum(),
                    x,
                    create_graph=True,
                    retain_graph=True
                )[0]
                grads_2.append(grad_2)

        return u, grads_1, grads_2


class Sine(nn.Module):
    """Sine activation function (useful for high-frequency solutions)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class AdaptiveActivation(nn.Module):
    """
    Adaptive activation function with learnable parameter.

    f(x) = a * activation(x)

    Can help with convergence in complex problems.
    """

    def __init__(self, activation: nn.Module, initial_value: float = 1.0):
        super().__init__()
        self.activation = activation
        self.a = nn.Parameter(torch.tensor(initial_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.a * self.activation(x)


class ResidualBlock(nn.Module):
    """Residual block for deeper networks."""

    def __init__(self, dim: int, activation: nn.Module):
        super().__init__()
        self.layer1 = nn.Linear(dim, dim)
        self.layer2 = nn.Linear(dim, dim)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.activation(self.layer1(x))
        x = self.layer2(x)
        return self.activation(x + residual)


class DeepPINN(PINN):
    """
    Deeper PINN with residual connections for complex problems.

    Useful for nonlinear analysis and 3D problems.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_blocks: int = 8,
        activation: str = 'tanh',
        fourier_features: bool = True,
        fourier_scale: float = 1.0,
    ):
        # Override parent init - build custom architecture
        nn.Module.__init__(self)

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fourier_features = fourier_features

        # Fourier encoding
        if fourier_features:
            self.fourier_dim = hidden_dim // 2
            self.B = nn.Parameter(
                torch.randn(input_dim, self.fourier_dim) * fourier_scale,
                requires_grad=False
            )
            network_input_dim = 2 * self.fourier_dim
        else:
            network_input_dim = input_dim

        activation_fn = self._get_activation(activation)

        # Input projection
        self.input_layer = nn.Sequential(
            nn.Linear(network_input_dim, hidden_dim),
            activation_fn
        )

        # Residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, activation_fn)
            for _ in range(num_blocks)
        ])

        # Output projection
        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fourier_features:
            x = self._fourier_encoding(x)

        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.output_layer(x)
