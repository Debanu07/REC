import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from chunk_experiment.preprocessing.bit_loader import BitLoader
from chunk_experiment.preprocessing.bit_chunk_splitter import (
    BitChunkSplitter
)

from models.binary_cnn1d_vae import BinaryCNN1DVAE


# =====================================
# Config
# =====================================

CHUNK_SIZE = 512
LATENT_DIM = 64
BATCH_SIZE = 256
EPOCHS = 200


# =====================================
# Device
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {DEVICE}")


# =====================================
# Load Bitstream
# =====================================

BIT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Duo_010_binary.txt"
)

loader = BitLoader(BIT_FILE)

bits = loader.load_bits()

print("\nTotal Bits:")
print(len(bits))


# =====================================
# Chunk Split
# =====================================

splitter = BitChunkSplitter(
    chunk_size=CHUNK_SIZE
)

chunks = splitter.split(bits)

print("\nChunk Shape:")
print(chunks.shape)


# =====================================
# Tensor
# =====================================

x = torch.tensor(
    chunks,
    dtype=torch.float32
)

x = x.unsqueeze(1)

print("\nCNN Shape:")
print(x.shape)


# =====================================
# Dataset
# =====================================

dataset = TensorDataset(x)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print(
    f"\nTotal Batches: {len(loader)}"
)


# =====================================
# Model
# =====================================

model = BinaryCNN1DVAE(
    sequence_length=CHUNK_SIZE,
    latent_dim=LATENT_DIM
).to(DEVICE)

optimizer = Adam(
    model.parameters(),
    lr=1e-3
)

criterion = nn.BCEWithLogitsLoss()


# =====================================
# Save Path
# =====================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "chunk_experiment_binary"
    / "outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = (
    OUTPUT_DIR
    / "binary_chunk_vae.pth"
)


# =====================================
# Training
# =====================================

best_loss = float("inf")

print("\nStarting Training...\n")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for batch in loader:

        batch_x = batch[0].to(
            DEVICE
        )

        optimizer.zero_grad()

        logits, mu, logvar = model(
            batch_x
        )

        recon_loss = criterion(
            logits,
            batch_x
        )

        kl_loss = -0.5 * torch.mean(
            1
            + logvar
            - mu.pow(2)
            - logvar.exp()
        )

        loss = (
            recon_loss
            +
            0.001 * kl_loss
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
        )

    epoch_loss = (
        running_loss
        /
        len(loader)
    )

    if epoch_loss < best_loss:

        best_loss = epoch_loss

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {epoch_loss:.6f}"
    )


print("\nTraining Complete.")

print(
    "\nBest Loss:",
    best_loss
)

print(
    "\nModel Saved To:"
)

print(MODEL_PATH)