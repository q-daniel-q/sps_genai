from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from app.bigram_model import BigramModel
from app.embedding_model import EmbeddingModel
from app.digit_generator import DigitGenerator
from app.image_classifier import ImageClassifier
from app.image_generators import DiffusionGenerator, EnergyGenerator
from app.llm_model import RL_MODEL_PATH, SFT_MODEL_PATH, LLMGenerator

app = FastAPI(title="SPS GenAI API")

# Sample corpus for the bigram model (from Module 3 activity)
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. \
It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective",
]

bigram_model = BigramModel(corpus)
embedding_model = EmbeddingModel("en_core_web_md")
image_classifier = ImageClassifier()  # loads app/models/cnn_cifar10.pth
digit_generator = DigitGenerator()  # loads app/models/gan_generator.pth
diffusion_generator = DiffusionGenerator()  # loads app/models/diffusion_unet.pth
energy_generator = EnergyGenerator()  # loads app/models/ebm_cifar10.pth
llm_generator = LLMGenerator(SFT_MODEL_PATH)  # GPT2 fine-tuned on Nectar (Module 9)
rl_generator = LLMGenerator(RL_MODEL_PATH)  # same GPT2 post-trained with RL (Assignment 5)

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


class EmbeddingRequest(BaseModel):
    word: str


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}


# ---------- Assignment 1: word embedding ----------
@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    word = request.word.strip()
    if not word:
        raise HTTPException(status_code=400, detail="word must not be empty")
    return embedding_model.embed(word)


@app.get("/embedding/{word}")
def get_embedding_by_path(word: str):
    return embedding_model.embed(word)


@app.get("/similarity")
def get_similarity(word1: str, word2: str):
    return {"word1": word1, "word2": word2,
            "similarity": embedding_model.similarity(word1, word2)}


# ---------- Assignment 2: CNN image classifier ----------
@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    """Upload an image and get its predicted CIFAR10 class."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="please upload an image file")
    image_bytes = await file.read()
    try:
        result = image_classifier.predict(image_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="could not read the image")
    return {"filename": file.filename, **result}


# ---------- Assignment 3: GAN hand-written digit generator ----------
@app.get(
    "/generate_digits",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def generate_digits(
    num_samples: int = Query(16, ge=1, le=64, description="How many digits to generate"),
    seed: int | None = Query(None, description="Optional random seed for repeatable output"),
):
    """Generate hand-written digits with the GAN and return them as a PNG grid."""
    png_bytes = digit_generator.generate_samples(num_samples=num_samples, seed=seed)
    return Response(content=png_bytes, media_type="image/png")


# ---------- Assignment 4: diffusion and energy-based image generators (CIFAR-10) ----------
@app.get(
    "/generate_diffusion",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def generate_diffusion(
    num_samples: int = Query(16, ge=1, le=64, description="How many images to generate"),
    diffusion_steps: int = Query(20, ge=1, le=200, description="Reverse diffusion steps (more = slower, usually cleaner)"),
    seed: int | None = Query(None, description="Optional random seed for repeatable output"),
):
    """Generate CIFAR-10 style images with the diffusion model and return them as a PNG grid."""
    png_bytes = diffusion_generator.generate_samples(num_samples=num_samples, diffusion_steps=diffusion_steps, seed=seed)
    return Response(content=png_bytes, media_type="image/png")


@app.get(
    "/generate_ebm",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def generate_ebm(
    num_samples: int = Query(16, ge=1, le=64, description="How many images to generate"),
        steps: int = Query(1000, ge=1, le=1000, description="Langevin dynamics steps (more = slower, lower energy)"),
    seed: int | None = Query(None, description="Optional random seed for repeatable output"),
):
    """Generate CIFAR-10 style images with the energy-based model (Langevin dynamics) as a PNG grid."""
    png_bytes = energy_generator.generate_samples(num_samples=num_samples, steps=steps, seed=seed)
    return Response(content=png_bytes, media_type="image/png")



# ---------- Module 9 Activity: fine-tuned GPT2 question answering ----------
@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):
    """start_word is the question, length is the maximum number of new tokens."""
    length = max(1, min(request.length, 200))
    generated_text = llm_generator.generate(request.start_word, max_new_tokens=length)
    return {"generated_text": generated_text}


# ---------- Assignment 5: GPT2 post-trained with reinforcement learning ----------
@app.post("/generate_with_rl")
def generate_with_rl(request: TextGenerationRequest):
    """Same as /generate_with_llm, but RL taught the model to start with "Sure" and give a short, complete answer."""
    length = max(1, min(request.length, 200))
    generated_text = rl_generator.generate(request.start_word, max_new_tokens=length)
    return {"generated_text": generated_text}