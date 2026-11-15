"""Train the diffusion model on CIFAR-10, following the training loop from Module 8 Practical 2.

Run from the project root:
    uv run python -m app.train_diffusion            # default number of epochs
    uv run python -m app.train_diffusion --epochs 5
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.diffusion_model import get_model

EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MODEL_PATH = os.path.join("app", "models", "diffusion_unet.pth")

torch.manual_seed(42)

device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)

# Images stay in [0, 1] here; the DiffusionModel normalizer maps them to [-1, 1]
train_transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])
test_transform = transforms.ToTensor()


def get_loaders():
    train_dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_dataset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


def train_diffusion(model, data_loader, criterion, optimizer, device="cpu", epochs=EPOCHS, val_loader=None):
    """Run several epochs of the diffusion training loop and return the model."""
    model.to(device)
    for epoch in range(epochs):
        losses = []
        progress = tqdm(data_loader, ncols=120, desc=f"Epoch {epoch+1}/{epochs}")
        for images, _ in progress:  # labels are not used
            images = images.to(device)
            loss = model.train_step(images, optimizer, criterion)
            losses.append(loss)
            progress.set_postfix(loss=f"{sum(losses) / len(losses):.4f}")

        if val_loader is not None:
            val_losses = [model.test_step(images.to(device), criterion) for images, _ in val_loader]
            print(f"Epoch {epoch+1} | Train loss: {sum(losses) / len(losses):.4f} | Val loss: {sum(val_losses) / len(val_losses):.4f}")

    print("Finished Training")
    return model


def save_model(model, path=MODEL_PATH):
    """Save the EMA network (used for generation) and the normalizer settings."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "ema_model_state_dict": model.ema_network.state_dict(),
            "normalizer_mean": model.normalizer_mean,
            "normalizer_std": model.normalizer_std,
        },
        path,
    )
    print(f"Model saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    print(f"Using device: {device}")
    train_loader, test_loader = get_loaders()
    model = get_model("Diffusion")
    model.set_normalizer(0.5, 0.5)  # [0, 1] -> [-1, 1]
    criterion = nn.MSELoss()  # compare predicted noise with the real noise
    optimizer = optim.AdamW(model.network.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    train_diffusion(model, train_loader, criterion, optimizer, device, args.epochs, val_loader=test_loader)
    save_model(model.to("cpu"))