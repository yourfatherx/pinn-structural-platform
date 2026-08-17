"""
Unit tests for PINN base network.
"""

import pytest
import torch
import numpy as np

from src.networks.base import PINN, DeepPINN, Sine, AdaptiveActivation


class TestPINN:
    """Test cases for base PINN network."""

    def test_initialization(self):
        """Test network initialization."""
        network = PINN(input_dim=2, output_dim=2)
        assert network.input_dim == 2
        assert network.output_dim == 2

    def test_forward_pass(self):
        """Test forward pass with batch input."""
        network = PINN(input_dim=2, output_dim=2)
        x = torch.randn(100, 2)
        output = network(x)

        assert output.shape == (100, 2)
        assert not torch.isnan(output).any()

    def test_activations(self):
        """Test different activation functions."""
        activations = ['tanh', 'relu', 'gelu', 'swish', 'sine']

        for act in activations:
            network = PINN(input_dim=2, output_dim=2, activation=act)
            x = torch.randn(50, 2)
            output = network(x)
            assert output.shape == (50, 2)

    def test_fourier_features(self):
        """Test Fourier feature encoding."""
        network = PINN(
            input_dim=2,
            output_dim=2,
            fourier_features=True,
            hidden_layers=[32, 32]
        )

        x = torch.randn(100, 2)
        output = network(x)
        assert output.shape == (100, 2)

    def test_gradient_computation(self):
        """Test automatic differentiation."""
        network = PINN(input_dim=2, output_dim=2)
        x = torch.randn(50, 2)

        u, grads_1, grads_2 = network.compute_gradients(x)

        # Check shapes
        assert u.shape == (50, 2)
        assert len(grads_1) == 2  # Two output components
        assert len(grads_2) == 4  # Two outputs × two spatial dims

    def test_device_placement(self):
        """Test network on different devices."""
        if torch.cuda.is_available():
            device = torch.device('cuda')
            network = PINN(input_dim=2, output_dim=2).to(device)
            x = torch.randn(100, 2).to(device)
            output = network(x)
            assert output.device == device


class TestDeepPINN:
    """Test cases for deeper residual PINN."""

    def test_initialization(self):
        """Test DeepPINN initialization."""
        network = DeepPINN(
            input_dim=2,
            output_dim=2,
            hidden_dim=64,
            num_blocks=4
        )
        assert len(network.blocks) == 4

    def test_forward_pass(self):
        """Test forward through residual blocks."""
        network = DeepPINN(input_dim=2, output_dim=2, num_blocks=8)
        x = torch.randn(100, 2)
        output = network(x)

        assert output.shape == (100, 2)
        assert not torch.isnan(output).any()

    def test_gradient_flow(self):
        """Test gradient backpropagation through deep network."""
        network = DeepPINN(input_dim=2, output_dim=2, num_blocks=8)
        x = torch.randn(50, 2, requires_grad=True)
        output = network(x)
        loss = output.sum()
        loss.backward()

        # Check gradients exist
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestActivations:
    """Test custom activation functions."""

    def test_sine_activation(self):
        """Test sine activation."""
        sine = Sine()
        x = torch.linspace(-np.pi, np.pi, 100)
        y = sine(x)

        assert y.shape == x.shape
        assert torch.allclose(y, torch.sin(x))

    def test_adaptive_activation(self):
        """Test adaptive activation with learnable parameter."""
        base_act = torch.nn.Tanh()
        adaptive = AdaptiveActivation(base_act, initial_value=2.0)

        assert adaptive.a.item() == 2.0

        x = torch.randn(100)
        y = adaptive(x)
        expected = 2.0 * torch.tanh(x)

        assert torch.allclose(y, expected)


class TestNetworkProperties:
    """Test network properties and invariants."""

    def test_output_range(self):
        """Test that network outputs are in reasonable range."""
        network = PINN(input_dim=2, output_dim=2, activation='tanh')

        # Normalized input
        x = torch.randn(1000, 2) * 0.1
        output = network(x)

        # With tanh activation and proper init, outputs should be bounded
        assert output.abs().max() < 100.0

    def test_deterministic(self):
        """Test that network is deterministic."""
        torch.manual_seed(42)
        network = PINN(input_dim=2, output_dim=2)

        x = torch.randn(100, 2)
        output1 = network(x)
        output2 = network(x)

        assert torch.allclose(output1, output2)

    def test_parameter_count(self):
        """Test parameter counting."""
        network = PINN(
            input_dim=2,
            output_dim=2,
            hidden_layers=[64, 64]
        )

        n_params = sum(p.numel() for p in network.parameters())
        expected = (2 * 64 + 64) + (64 * 64 + 64) + (64 * 2 + 2)

        assert n_params == expected


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
