import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT))

import torch

from models.binary_cnn1d_vae import (
    BinaryCNN1DVAE
)

from rec.binary_rejection_sampler import (
    BinaryRejectionSampler
)


# =====================================
# Paths
# =====================================

REC_FILE = (
    PROJECT_ROOT
    / "transmitter"
    / "compressed.rec"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "chunk_experiment_binary"
    / "outputs"
    / "binary_chunk_vae.pth"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "receiver"
    / "reconstructed_binary.txt"
)


# =====================================
# Device
# =====================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"\nUsing Device: {DEVICE}"
)


# =====================================
# Read REC File
# =====================================

with open(
    REC_FILE,
    "r"
) as f:

    lines = f.readlines()

header = (
    lines[0]
    .strip()
    .split(",")
)

CHUNK_SIZE = int(header[0])

LATENT_DIM = int(header[1])

NUM_PROPOSALS = int(header[2])

NUM_CHUNKS = int(header[3])

print("\nREC Metadata")

print(
    "Chunk Size:",
    CHUNK_SIZE
)

print(
    "Latent Dim:",
    LATENT_DIM
)

print(
    "Num Proposals:",
    NUM_PROPOSALS
)

print(
    "Num Chunks:",
    NUM_CHUNKS
)


# =====================================
# Load Decoder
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

print(
    "\nDecoder Loaded"
)


# =====================================
# REC Reconstruction
# =====================================

sampler = BinaryRejectionSampler(
    latent_dim=LATENT_DIM,
    num_proposals=NUM_PROPOSALS
)

output_handle = open(
    OUTPUT_FILE,
    "w"
)

print(
    "\nStarting Reconstruction..."
)

with torch.no_grad():

    for idx, line in enumerate(
        lines[1:]
    ):

        chunk_id, accepted_index = (
            line.strip()
            .split(",")
        )

        chunk_id = int(
            chunk_id
        )

        accepted_index = int(
            accepted_index
        )

        # ==========================
        # Reconstruct Latent
        # ==========================

        z = sampler.reconstruct(
            accepted_index=
                accepted_index,
            seed=
                chunk_id
        )

        z = (
            z.unsqueeze(0)
            .to(DEVICE)
        )

        # ==========================
        # Decode
        # ==========================

        logits = model.decode(
            z
        )

        probs = torch.sigmoid(
            logits
        )

        bits = (
            probs > 0.5
        ).int()

        bits = (
            bits
            .squeeze()
            .cpu()
            .numpy()
        )

        # ==========================
        # Write Directly To File
        # ==========================

        chunk_string = "".join(
            str(int(b))
            for b in bits
        )

        output_handle.write(
            chunk_string
        )

        if idx % 10000 == 0:

            print(
                f"Decoded "
                f"{idx}/{NUM_CHUNKS}"
            )

output_handle.close()

print(
    "\nReconstruction Complete"
)

print(
    "\nOutput Saved To:"
)

print(
    OUTPUT_FILE
)