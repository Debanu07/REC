import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT))

import torch
import pandas as pd

from chunk_experiment.preprocessing.bit_loader import BitLoader
from chunk_experiment.preprocessing.bit_chunk_splitter import (
    BitChunkSplitter
)

from models.binary_cnn1d_vae import BinaryCNN1DVAE
from rec.binary_rejection_sampler import (
    BinaryRejectionSampler
)

# =====================================
# Config
# =====================================

CHUNK_SIZE = 512
LATENT_DIM = 64
NUM_PROPOSALS = 8

# =====================================
# Device
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"\nUsing Device: {DEVICE}")

# =====================================
# Paths
# =====================================

BIT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Duo_006_binary.txt"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "chunk_experiment_binary"
    / "outputs"
    / "binary_chunk_vae.pth"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "chunk_experiment_binary"
    / "outputs"
    / "binary_chunk_results.csv"
)

# =====================================
# Load Bits
# =====================================

loader = BitLoader(
    BIT_FILE
)

bits = loader.load_bits()

print("\nTotal Bits:")
print(len(bits))

# =====================================
# Split Chunks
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
# Load Model
# =====================================

model = BinaryCNN1DVAE(
    sequence_length=CHUNK_SIZE,
    latent_dim=LATENT_DIM
).to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.eval()

print("\nModel Loaded.")

# =====================================
# REC
# =====================================

sampler = BinaryRejectionSampler(
    num_proposals=NUM_PROPOSALS
)

# =====================================
# Metrics
# =====================================

total_wrong_bits = 0
total_bits = 0

proposal_sum = 0
acceptance_sum = 0
accepted_index_sum = 0

num_chunks = len(x)

print(
    f"\nProcessing {num_chunks} Chunks..."
)

# =====================================
# Testing
# =====================================

with torch.no_grad():

    for idx in range(num_chunks):

        chunk = (
            x[idx]
            .unsqueeze(0)
            .to(DEVICE)
        )

        mu, logvar = model.encode(
            chunk
        )

        rec_output = sampler.sample(
            mu.squeeze(0),
            logvar.squeeze(0)
        )

        accepted_z = (
            rec_output["latent"]
            .unsqueeze(0)
        )

        logits = model.decode(
            accepted_z
        )

        probs = torch.sigmoid(
            logits
        )

        reconstructed_bits = (
            probs > 0.5
        ).float()

        wrong_bits = (
            reconstructed_bits
            != chunk
        ).sum().item()

        total_wrong_bits += (
            wrong_bits
        )

        total_bits += (
            chunk.numel()
        )

        proposal_sum += (
            rec_output[
                "proposal_count"
            ]
        )

        acceptance_sum += (
            rec_output[
                "acceptance_rate"
            ]
        )

        accepted_index_sum += (
            rec_output[
                "accepted_index"
            ]
        )

        if idx % 10000 == 0:

            print(
                f"Processed "
                f"{idx}/{num_chunks}"
            )


# =====================================
# BER / Accuracy
# =====================================

ber = (
    total_wrong_bits
    /
    total_bits
)

accuracy = (
    1.0 - ber
) * 100


# =====================================
# Dataset Compression
# =====================================

compressed_representation = (
    num_chunks
    * LATENT_DIM
)

compression_ratio = (
    total_bits
    /
    compressed_representation
)

bandwidth_savings = (
    1
    -
    (
        compressed_representation
        /
        total_bits
    )
) * 100

# =====================================
# REC Metrics
# =====================================

avg_proposals = (
    proposal_sum
    / num_chunks
)

avg_acceptance = (
    acceptance_sum
    / num_chunks
)

avg_accepted_index = (
    accepted_index_sum
    / num_chunks
)


# =====================================
# Save Results
# =====================================

results = pd.DataFrame({

    "BER":
        [ber],

    "Accuracy (%)":
        [accuracy],

    "Compression Ratio":
        [compression_ratio],

    "Bandwidth Savings (%)":
        [bandwidth_savings],

    "Average Proposal Count":
        [avg_proposals],

    "Average Acceptance Rate (%)":
        [avg_acceptance],

    "Average Accepted Index":
        [avg_accepted_index],

    "Total Bits":
        [total_bits],

    "Wrong Bits":
        [total_wrong_bits]
})

results.to_csv(
    RESULTS_PATH,
    index=False
)

# =====================================
# Final Results
# =====================================

print("\n===== FINAL RESULTS =====\n")

print(
    f"BER: {ber:.8f}"
)

print(
    f"Accuracy (%): "
    f"{accuracy:.4f}"
)

print(
    f"Compression Ratio: "
    f"{compression_ratio:.4f}"
)

print(
    f"Bandwidth Savings (%): "
    f"{bandwidth_savings:.4f}"
)

print(
    f"Average Proposal Count: "
    f"{avg_proposals:.2f}"
)

print(
    f"Average Acceptance Rate (%): "
    f"{avg_acceptance:.4f}"
)

print(
    f"Average Accepted Index: "
    f"{avg_accepted_index:.2f}"
)

print(
    f"Total Bits: "
    f"{total_bits}"
)

print(
    f"Wrong Bits: "
    f"{total_wrong_bits}"
)

print("\nResults Saved To:")
print(RESULTS_PATH)

# =====================================
# Print Results
# =====================================

print("\n===== FINAL RESULTS =====\n")

print(
    f"BER: {ber:.8f}"
)

print(
    f"Accuracy (%): "
    f"{accuracy:.4f}"
)

print(
    f"Compression Ratio: "
    f"{compression_ratio:.2f}"
)

print(
    f"Bandwidth Savings (%): "
    f"{bandwidth_savings:.4f}"
)

print(
    f"Average Proposal Count: "
    f"{avg_proposals:.2f}"
)

print(
    f"Average Acceptance Rate (%): "
    f"{avg_acceptance:.4f}"
)

print(
    f"Average Accepted Index: "
    f"{avg_accepted_index:.2f}"
)

print(
    f"Total Bits: "
    f"{total_bits}"
)

print(
    f"Wrong Bits: "
    f"{total_wrong_bits}"
)

print("\nResults Saved To:")
print(RESULTS_PATH)