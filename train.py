import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
from pathlib import Path

from preprocessing.csv_json_loader import CSVJSONLoader
from preprocessing.normalizer import DataNormalizer
from preprocessing.fixed_window_splitter import FixedWindowSplitter

from models.cnn1d_vae import (
    CNN1DVAE,
    vae_loss
)


# ===================================
# DEVICE
# ===================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

torch.backends.cudnn.benchmark = True

print(f"\nUsing Device: {DEVICE}\n")


# ===================================
# CONFIG
# ===================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Duo_008_24-6-25_to_29-7-25.csv"
)

MODEL_SAVE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "cnn1d_vae.pth"
)

WINDOW_SIZE = 512

BATCH_SIZE = 16

EPOCHS = 100

LEARNING_RATE = 1e-3

LATENT_DIM = 256


# ===================================
# LOAD DATA
# ===================================

print("\nLoading data...\n")

loader = CSVJSONLoader(DATA_PATH)

data = loader.get_numerical_data()

print("Original Data Shape:")

print(data.shape)


# ===================================
# NORMALIZATION
# ===================================

print("\nNormalizing data...\n")

normalizer = DataNormalizer()

normalized_data = normalizer.fit_transform(
    data
)

print(
    "Normalized Shape:",
    normalized_data.shape
)


# ===================================
# WINDOW SPLITTING
# ===================================

print("\nGenerating windows...\n")

splitter = FixedWindowSplitter(
    window_size=WINDOW_SIZE
)

windows = splitter.split(
    normalized_data
)

print("Windows Shape:")

print(windows.shape)


# ===================================
# CNN1D INPUT FORMAT
# ===================================

# Current:
# (num_windows, 512, 6)

# CNN1D expects:
# (batch, channels, sequence_length)

windows = np.transpose(
    windows,
    (0, 2, 1)
)

print("\nCNN1D Input Shape:")

print(windows.shape)


# ===================================
# PYTORCH DATASET
# ===================================

tensor_data = torch.tensor(
    windows,
    dtype=torch.float32
)

dataset = TensorDataset(
    tensor_data
)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True
)


# ===================================
# MODEL
# ===================================

model = CNN1DVAE(
    input_channels=6,
    sequence_length=WINDOW_SIZE,
    latent_dim=LATENT_DIM
).to(DEVICE)

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ===================================
# TRAINING LOOP
# ===================================

print("\nStarting Deep Residual CNN1D-VAE training...\n")

model.train()

for epoch in range(EPOCHS):

    total_loss = 0

    total_recon = 0

    total_kl = 0

    for batch in dataloader:

        x = batch[0].to(DEVICE)

        optimizer.zero_grad()

        (
            reconstruction,
            mu,
            logvar,
            accepted_indices,
            scores,
            num_proposals
        ) = model(x)

        loss, recon_loss, kl_loss = vae_loss(
            reconstruction,
            x,
            mu,
            logvar
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        total_recon += recon_loss.item()

        total_kl += kl_loss.item()

    avg_loss = total_loss / len(dataloader)

    avg_recon = total_recon / len(dataloader)

    avg_kl = total_kl / len(dataloader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {avg_loss:.6f} | "
        f"Recon: {avg_recon:.6f} | "
        f"KL: {avg_kl:.6f}"
    )


# ===================================
# SAVE MODEL
# ===================================

MODEL_SAVE_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

torch.save(
    model.state_dict(),
    MODEL_SAVE_PATH
)

print(
    f"\nModel saved to:\n{MODEL_SAVE_PATH}"
)
