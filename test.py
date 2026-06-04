import torch
import numpy as np
import pandas as pd

from pathlib import Path

from preprocessing.csv_json_loader import (
    CSVJSONLoader
)

from preprocessing.normalizer import (
    DataNormalizer
)

from preprocessing.fixed_window_splitter import (
    FixedWindowSplitter
)

from models.cnn1d_vae import (
    CNN1DVAE
)

from evaluation.metrics import (
    EvaluationMetrics
)


# =========================================
# DEVICE
# =========================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {DEVICE}\n")


# =========================================
# CONFIG
# =========================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Duo_006_24-6-25_to_06-8-25.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "cnn1d_vae.pth"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "results.csv"
)

RECONSTRUCTION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "reconstructed"
    / "reconstruction.npy"
)

WINDOW_SIZE = 512

LATENT_DIM = 256


# =========================================
# LOAD DATA
# =========================================

print("\nLoading data...\n")

loader = CSVJSONLoader(
    DATA_PATH
)

data = loader.get_numerical_data()

print("Original Data Shape:")

print(data.shape)


# =========================================
# NORMALIZATION
# =========================================

print("\nNormalizing data...\n")

normalizer = DataNormalizer()

normalized_data = (
    normalizer.fit_transform(
        data
    )
)

print(
    "Normalized Shape:",
    normalized_data.shape
)


# =========================================
# WINDOW SPLITTING
# =========================================

print("\nGenerating windows...\n")

splitter = FixedWindowSplitter(
    window_size=WINDOW_SIZE
)

windows = splitter.split(
    normalized_data
)

print(
    "Windows Shape:"
)

print(
    windows.shape
)


# =========================================
# CNN1D FORMAT
# =========================================

windows = np.transpose(
    windows,
    (0, 2, 1)
)

print("\nCNN1D Input Shape:")

print(windows.shape)


# =========================================
# TENSOR CONVERSION
# =========================================

x = torch.tensor(
    windows,
    dtype=torch.float32
).to(DEVICE)


# =========================================
# LOAD MODEL
# =========================================

print("\nLoading trained REC model...\n")

model = CNN1DVAE(
    input_channels=6,
    sequence_length=WINDOW_SIZE,
    latent_dim=LATENT_DIM
).to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print(
    "REC model loaded successfully."
)


# =========================================
# INFERENCE
# =========================================

print("\nRunning reconstruction...\n")

with torch.no_grad():

    (
        reconstruction,
        mu,
        logvar,
        accepted_indices,
        scores,
        num_proposals
    ) = model(x)

reconstruction = (
    reconstruction
    .cpu()
    .numpy()
)

mu = (
    mu
    .cpu()
    .numpy()
)

logvar = (
    logvar
    .cpu()
    .numpy()
)

print(
    "\nReconstruction completed."
)


# =========================================
# EVALUATION
# =========================================

print("\nComputing evaluation metrics...\n")

metrics = EvaluationMetrics()

summary = metrics.generate_summary(

    original=windows,

    reconstructed=reconstruction,

    accepted_indices=accepted_indices,

    latent_shape=mu.shape,

    num_proposals=num_proposals
)


# =========================================
# PRINT RESULTS
# =========================================

print("\n===== FINAL EVALUATION =====\n")

for key, value in summary.items():

    print(f"{key}: {value}")


# =========================================
# SAVE RESULTS
# =========================================

results_df = pd.DataFrame(
    [summary]
)

RESULTS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    RESULTS_PATH,
    index=False
)

print(
    f"\nResults saved to:\n{RESULTS_PATH}"
)


# =========================================
# SAVE RECONSTRUCTION
# =========================================

Path(
    RECONSTRUCTION_PATH
).parent.mkdir(
    parents=True,
    exist_ok=True
)

np.save(
    RECONSTRUCTION_PATH,
    reconstruction
)

print(
    f"\nReconstruction saved to:\n{RECONSTRUCTION_PATH}"
)


# =========================================
# SAMPLE OUTPUTS
# =========================================

print("\n===== SAMPLE ORIGINAL =====\n")

print(
    windows[0][0][:20]
)

print("\n===== SAMPLE RECONSTRUCTION =====\n")

print(
    reconstruction[0][0][:20]
)

print("\n===== ACCEPTED LATENT INDICES =====\n")

print(
    accepted_indices[:20]
)

print("\n===== SCORE SHAPE =====\n")

print(
    scores.shape
)
