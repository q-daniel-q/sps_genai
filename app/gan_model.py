"""GAN architecture for Assignment 3 (MNIST hand-written digits)."""

import torch.nn as nn

LATENT_DIM = 100  # size of the noise vector z


class Generator(nn.Module):
    """Noise vector (batch, 100) -> image (batch, 1, 28, 28)."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super(Generator, self).__init__()
        # Fully connected layer to 7 x 7 x 128, then reshape
        self.fc = nn.Linear(latent_dim, 7 * 7 * 128)
        self.net = nn.Sequential(
            # 128 x 7 x 7 -> 64 x 14 x 14
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # 64 x 14 x 14 -> 1 x 28 x 28
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # pixel values in [-1, 1]
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)  # reshape
        return self.net(x)


class Discriminator(nn.Module):
    """Image (batch, 1, 28, 28) -> one real/fake score per image."""

    def __init__(self):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            # 1 x 28 x 28 -> 64 x 14 x 14
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            # 64 x 14 x 14 -> 128 x 7 x 7
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        # Flatten and apply a Linear layer to get a single output
        self.fc = nn.Linear(128 * 7 * 7, 1)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)  # flatten
        # Returns a logit; BCEWithLogitsLoss applies the sigmoid to get the probability
        return self.fc(x)


def get_model(model_name: str):
    """Return the requested model, following the helper library pattern from the class activity."""
    if model_name == "GAN":
        return Generator(), Discriminator()
    raise ValueError(f"Unknown model name: {model_name}")