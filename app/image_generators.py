"""Load the trained diffusion and energy models and generate CIFAR-10 style images as PNG grids."""

import io
import os

import torch
from PIL import Image
from torchvision.utils import make_grid

from app.diffusion_model import IMAGE_SIZE, DiffusionModel, UNet
from app.energy_model import NUM_CHANNELS, EnergyModel, generate_samples

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DIFFUSION_PATH = os.path.join(MODELS_DIR, "diffusion_unet.pth")
EBM_PATH = os.path.join(MODELS_DIR, "ebm_cifar10.pth")


def to_png_grid(images: torch.Tensor, scale: int = 4) -> bytes:
    """images: (B, 3, H, W) in [0, 1] -> one PNG grid, enlarged so 32x32 images are easy to see."""
    grid = make_grid(images.cpu(), nrow=min(images.size(0), 8), padding=2, pad_value=1.0)
    array = (grid.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8")
    image = Image.fromarray(array)
    image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class DiffusionGenerator:
    def __init__(self, model_path: str = DIFFUSION_PATH):
        checkpoint = torch.load(model_path, map_location="cpu")
        self.model = DiffusionModel(UNet())
        self.model.ema_network.load_state_dict(checkpoint["ema_model_state_dict"])
        self.model.set_normalizer(checkpoint["normalizer_mean"], checkpoint["normalizer_std"])
        self.model.eval()

    def generate_samples(self, num_samples: int = 16, diffusion_steps: int = 20, seed: int | None = None) -> bytes:
        """Start from pure noise and run the reverse diffusion for diffusion_steps steps."""
        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed)
            images = self.model.generate(num_images=num_samples, diffusion_steps=diffusion_steps, image_size=IMAGE_SIZE)
        return to_png_grid(images)


class EnergyGenerator:
    def __init__(self, model_path: str = EBM_PATH):
        self.model = EnergyModel()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()
        # Sampling only needs gradients with respect to the input images, not the weights
        for param in self.model.parameters():
            param.requires_grad_(False)

    def generate_samples(
        self, num_samples: int = 16, steps: int = 256, step_size: float = 10.0, noise_std: float = 0.005,
        seed: int | None = None,
    ) -> bytes:
        """Start from uniform noise in [-1, 1] and run Langevin dynamics to lower the energy."""
        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed)
            start = torch.rand((num_samples, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)) * 2 - 1
            images = generate_samples(self.model, start, steps, step_size, noise_std)
        return to_png_grid((images + 1) / 2)  # [-1, 1] -> [0, 1]