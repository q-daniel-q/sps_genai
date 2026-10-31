"""Load the trained GAN generator and create hand-written digit images."""

import io
import os

import torch
from PIL import Image
from torchvision.utils import make_grid

from app.gan_model import LATENT_DIM, Generator

DEFAULT_GENERATOR_PATH = os.path.join(os.path.dirname(__file__), "models", "gan_generator.pth")


class DigitGenerator:
    def __init__(self, model_path: str = DEFAULT_GENERATOR_PATH):
        self.generator = Generator()
        self.generator.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.generator.eval()  # BatchNorm uses its running statistics at inference

    def generate_samples(self, num_samples: int = 16, seed: int | None = None) -> bytes:
        """Sample noise vectors, run the generator, and return the digits as one PNG grid."""
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        z = torch.randn(num_samples, LATENT_DIM, generator=g)
        with torch.no_grad():
            images = self.generator(z)  # values in [-1, 1]
        images = (images + 1) / 2  # back to [0, 1]

        grid = make_grid(images, nrow=min(num_samples, 8), padding=2, pad_value=1.0)
        array = (grid[0].numpy() * 255).astype("uint8")  # grayscale: keep one channel
        image = Image.fromarray(array).resize(
            (array.shape[1] * 4, array.shape[0] * 4), Image.NEAREST
        )  # enlarge 4x so the 28x28 digits are easy to see

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()