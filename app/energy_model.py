"""Energy-based model for CIFAR-10, adapted from Module 8 Practical 1 (EnergyBasedMethods).

Changes from the notebook: 3 input channels (RGB) instead of 1, since CIFAR-10 is in color.
"""

import random

import numpy as np
import torch
import torch.nn as nn

IMAGE_SIZE = 32
NUM_CHANNELS = 3


# Swish activation function
def swish(x):
    return x * torch.sigmoid(x)


class EnergyModel(nn.Module):
    """Image (B, 3, 32, 32) -> one energy score per image (low energy = realistic)."""

    def __init__(self, in_channels: int = NUM_CHANNELS):
        super(EnergyModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2)  # 32 -> 16
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)  # 16 -> 8
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 8 -> 4
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)  # 4 -> 2

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = swish(self.conv1(x))
        x = swish(self.conv2(x))
        x = swish(self.conv3(x))
        x = swish(self.conv4(x))
        x = self.flatten(x)
        x = swish(self.fc1(x))
        return self.fc2(x)


def generate_samples(nn_energy_model, inp_imgs, steps, step_size, noise_std):
    """Langevin dynamics: gradient descent on the INPUT images to lower their energy.

    The model weights stay fixed. Gradients are taken with respect to inp_imgs,
    not the parameters, using torch.autograd.grad.
    """
    nn_energy_model.eval()

    for _ in range(steps):
        # Add noise without tracking gradients
        with torch.no_grad():
            noise = torch.randn_like(inp_imgs) * noise_std
            inp_imgs = (inp_imgs + noise).clamp(-1.0, 1.0)

        inp_imgs.requires_grad_(True)

        # Compute energy and the gradient of the energy with respect to the input images
        energy = nn_energy_model(inp_imgs)
        grads, = torch.autograd.grad(energy, inp_imgs, grad_outputs=torch.ones_like(energy))

        # Gradient clipping for stable sampling, then step towards lower energy
        with torch.no_grad():
            grads = grads.clamp(-0.03, 0.03)
            inp_imgs = (inp_imgs - step_size * grads).clamp(-1.0, 1.0)

    return inp_imgs.detach()


class Buffer:
    """Replay buffer of previously generated samples, used as starting points for Langevin dynamics."""

    def __init__(self, model, device, batch_size=128):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        # start with random images in the buffer
        self.examples = [
            torch.rand((1, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE), device=self.device) * 2 - 1
            for _ in range(batch_size)
        ]

    def sample_new_exmps(self, steps, step_size, noise):
        n_new = np.random.binomial(self.batch_size, 0.05)

        # Generate new random images for around 5% of the inputs
        new_rand_imgs = torch.rand((n_new, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE), device=self.device) * 2 - 1

        # Sample old images from the buffer for the rest
        old_imgs = torch.cat(random.choices(self.examples, k=self.batch_size - n_new), dim=0)

        inp_imgs = torch.cat([new_rand_imgs, old_imgs], dim=0)

        # Run Langevin dynamics
        new_imgs = generate_samples(self.model, inp_imgs, steps, step_size, noise)

        # Update buffer
        self.examples = list(torch.split(new_imgs, 1, dim=0)) + self.examples
        self.examples = self.examples[:8192]

        return new_imgs


class EBM(nn.Module):
    """Wraps the energy network with the contrastive divergence training step from the notebook."""

    def __init__(self, model, alpha, steps, step_size, noise, device):
        super().__init__()
        self.device = device
        self.model = model
        self.buffer = Buffer(self.model, device=device)

        self.alpha = alpha
        self.steps = steps
        self.step_size = step_size
        self.noise = noise

    def train_step(self, real_imgs, optimizer):
        real_imgs = real_imgs + torch.randn_like(real_imgs) * self.noise
        real_imgs = torch.clamp(real_imgs, -1.0, 1.0)

        fake_imgs = self.buffer.sample_new_exmps(
            steps=self.steps, step_size=self.step_size, noise=self.noise
        )

        inp_imgs = torch.cat([real_imgs, fake_imgs], dim=0)
        inp_imgs = inp_imgs.clone().detach().to(self.device).requires_grad_(False)

        self.model.train()
        out_scores = self.model(inp_imgs)
        real_out, fake_out = torch.split(out_scores, [real_imgs.size(0), fake_imgs.size(0)], dim=0)

        # Contrastive divergence: push real energy down, fake energy up
        cdiv_loss = real_out.mean() - fake_out.mean()
        reg_loss = self.alpha * (real_out.pow(2).mean() + fake_out.pow(2).mean())
        loss = cdiv_loss + reg_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
        optimizer.step()

        return {
            "loss": loss.item(),
            "cdiv": cdiv_loss.item(),
            "real": real_out.mean().item(),
            "fake": fake_out.mean().item(),
        }


def get_model(model_name: str):
    """Return the requested model, following the helper library pattern from the class activity."""
    if model_name == "EBM":
        return EnergyModel()
    raise ValueError(f"Unknown model name: {model_name}")