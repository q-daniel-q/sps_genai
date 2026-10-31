"""Train the GAN on MNIST.

Run from the project root:
    uv run python -m app.train_gan
"""

import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.gan_model import LATENT_DIM, get_model

EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.0002
GENERATOR_PATH = os.path.join("app", "models", "gan_generator.pth")

torch.manual_seed(42)

device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)

# Scale pixels to [-1, 1] so real images match the generator's Tanh output
transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
)


def get_loader():
    dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


def train_gan(model, data_loader, criterion, optimizer, device="cpu", epochs=EPOCHS):
    """Alternate one discriminator update and one generator update per batch."""
    generator, discriminator = model
    opt_g, opt_d = optimizer

    for epoch in range(epochs):
        generator.train()
        discriminator.train()
        progress = tqdm(data_loader, ncols=120, desc=f"Epoch {epoch+1}/{epochs}")
        for real_images, _ in progress:  # labels are not used
            real_images = real_images.to(device)
            batch_size = real_images.size(0)
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # 1. Train the discriminator: real images -> 1, generated images -> 0
            z = torch.randn(batch_size, LATENT_DIM, device=device)
            fake_images = generator(z)
            loss_d = criterion(discriminator(real_images), real_labels) + criterion(
                discriminator(fake_images.detach()), fake_labels
            )
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            # 2. Train the generator: try to make the discriminator output 1 for fakes
            loss_g = criterion(discriminator(fake_images), real_labels)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            progress.set_postfix({"loss_D": f"{loss_d.item():.3f}", "loss_G": f"{loss_g.item():.3f}"})

    print("Finished Training")
    return generator, discriminator


def save_generator(generator, path=GENERATOR_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(generator.state_dict(), path)
    print(f"Generator saved to {path}")


if __name__ == "__main__":
    print(f"Using device: {device}")
    generator, discriminator = get_model("GAN")
    generator, discriminator = generator.to(device), discriminator.to(device)
    criterion = nn.BCEWithLogitsLoss()  # sigmoid + binary cross entropy
    opt_g = optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    train_gan((generator, discriminator), get_loader(), criterion, (opt_g, opt_d), device)
    save_generator(generator.to("cpu"))