"""Train the energy-based model on CIFAR-10, following Module 8 Practical 1.

Run from the project root:
    uv run python -m app.train_ebm            # default number of epochs
    uv run python -m app.train_ebm --epochs 3
"""

import argparse
import os

import numpy as np
import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.energy_model import EBM, get_model

EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 1e-4
# Langevin sampling hyperparameters used during training
ALPHA = 0.1  # weight of the regularization term
STEPS = 60  # gradient steps per batch to create fake images
STEP_SIZE = 10  # how far each step moves the image
NOISE = 0.005  # noise added at each step
MODEL_PATH = os.path.join("app", "models", "ebm_cifar10.pth")

torch.manual_seed(42)
np.random.seed(42)

device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)

# Scale pixels to [-1, 1], the range the Langevin sampler works in
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


def get_loader():
    train_dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    return DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)


def train_ebm(ebm, data_loader, optimizer, device="cpu", epochs=EPOCHS):
    """Run several epochs of contrastive divergence training and return the model."""
    for epoch in range(epochs):
        progress = tqdm(data_loader, ncols=120, desc=f"Epoch {epoch+1}/{epochs}")
        for real_imgs, _ in progress:  # labels are not used
            metrics = ebm.train_step(real_imgs.to(device), optimizer)
            progress.set_postfix(
                {"cdiv": f"{metrics['cdiv']:.3f}", "real": f"{metrics['real']:.3f}", "fake": f"{metrics['fake']:.3f}"}
            )
    print("Finished Training")
    return ebm


def save_model(model, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    print(f"Using device: {device}")
    energy_net = get_model("EBM").to(device)
    ebm = EBM(energy_net, alpha=ALPHA, steps=STEPS, step_size=STEP_SIZE, noise=NOISE, device=device)
    optimizer = optim.Adam(energy_net.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.999))
    train_ebm(ebm, get_loader(), optimizer, device, args.epochs)
    save_model(energy_net.to("cpu"))