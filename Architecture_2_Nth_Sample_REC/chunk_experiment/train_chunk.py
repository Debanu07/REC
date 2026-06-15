import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT))
import torch
import torch.nn.functional as F
from torch.optim import Adam
from pathlib import Path
import numpy as np

from preprocessing.csv_json_loader import CSVJSONLoader
from preprocessing.normalizer import DataNormalizer
from preprocessing.nth_sampler import NthSampler

from chunk_experiment.preprocessing.chunk_splitter import ChunkSplitter

from models.cnn1d_vae import CNN1DVAE


# ==================================================
# Device
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {DEVICE}\n")


# ==================================================
# Paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Duo_008_24-6-25_to_29-7-25.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "chunk_experiment"
    / "outputs"
    / "cnn1d_vae_chunk.pth"
)

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# Load Data
# ==================================================

loader = CSVJSONLoader(DATA_PATH)

data = loader.get_numerical_data()

print("Original Shape:")
print(data.shape)


# ==================================================
# Normalize
# ==================================================

normalizer = DataNormalizer()

data = normalizer.fit_transform(data)

print("\nNormalized Shape:")
print(data.shape)


# ==================================================
# Nth Sampling
# ==================================================

sampler = NthSampler(n=512)

data = sampler.sample(data)

print("\nSampled Shape:")
print(data.shape)


# ==================================================
# Chunking
# ==================================================

chunk_splitter = ChunkSplitter(
    chunk_size=128
)

chunks = chunk_splitter.split(data)

print("\nChunk Shape:")
print(chunks.shape)

# (N,128,6)
# -> (N,6,128)

chunks = np.transpose(
    chunks,
    (0, 2, 1)
)

print("\nCNN Shape:")
print(chunks.shape)


# ==================================================
# Tensor
# ==================================================

x = torch.tensor(
    chunks,
    dtype=torch.float32
).to(DEVICE)


# ==================================================
# Model
# ==================================================

model = CNN1DVAE(
    input_channels=6,
    sequence_length=128,
    latent_dim=128
).to(DEVICE)

optimizer = Adam(
    model.parameters(),
    lr=1e-3
)


# ==================================================
# Training
# ==================================================

EPOCHS = 200

beta = 0.001

best_loss = float("inf")

print("\nStarting Training...\n")

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    reconstruction, mu, logvar = model(x)

    reconstruction_loss = F.mse_loss(
        reconstruction,
        x
    )

    kl_loss = -0.5 * torch.mean(
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    loss = (
        reconstruction_loss
        +
        beta * kl_loss
    )

    loss.backward()

    optimizer.step()

    if loss.item() < best_loss:

        best_loss = loss.item()

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {loss.item():.6f} "
        f"MSE: {reconstruction_loss.item():.6f} "
        f"KL: {kl_loss.item():.6f}"
    )


print("\nTraining Complete.")

print("\nBest Loss:")
print(best_loss)

print("\nModel Saved To:")
print(MODEL_PATH)