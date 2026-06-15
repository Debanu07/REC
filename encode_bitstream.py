import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT))

import torch

from chunk_experiment.preprocessing.bit_loader import BitLoader
from chunk_experiment.preprocessing.bit_chunk_splitter import (
    BitChunkSplitter
)

from models.binary_cnn1d_vae import (
    BinaryCNN1DVAE
)

from transmitter.rec_encoder import (
    RECEncoder
)


# =====================================
# Config
# =====================================

CHUNK_SIZE = 512
LATENT_DIM = 64
NUM_PROPOSALS = 64

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"\nUsing Device: {DEVICE}"
)


# =====================================
# Paths
# =====================================

BIT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Duo_010_binary.txt"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "chunk_experiment_binary"
    / "outputs"
    / "binary_chunk_vae.pth"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "transmitter"
    / "compressed.rec"
)


# =====================================
# Load Bitstream
# =====================================

loader = BitLoader(
    BIT_FILE
)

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

del bits


# =====================================
# Tensor
# =====================================

x = torch.tensor(
    chunks,
    dtype=torch.float32
)

x = x.unsqueeze(1)

print("\nTensor Shape:")
print(x.shape)


# =====================================
# Load Encoder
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

print("\nEncoder Loaded")


# =====================================
# REC Encoder
# =====================================

rec_encoder = RECEncoder(
    latent_dim=LATENT_DIM,
    num_proposals=NUM_PROPOSALS
)

print(
    "\nREC Encoder Ready"
)


# =====================================
# Create REC File
# =====================================

with open(
    OUTPUT_FILE,
    "w"
) as f:

    # Header

    f.write(
        f"{CHUNK_SIZE},"
        f"{LATENT_DIM},"
        f"{NUM_PROPOSALS},"
        f"{len(x)}\n"
    )

    print(
        "\nStarting REC Encoding..."
    )

    with torch.no_grad():

        for chunk_id in range(
            len(x)
        ):

            chunk = (
                x[chunk_id]
                .unsqueeze(0)
                .to(DEVICE)
            )

            # =========================
            # Encoder
            # =========================

            mu, _ = model.encode(
                chunk
            )

            # =========================
            # REC Encoder
            # =========================

            code = rec_encoder.encode(
                mu.squeeze(0),
                chunk_id
            )

            # =========================
            # Save REC Code
            # =========================

            f.write(
                f"{chunk_id},"
                f"{code['accepted_index']}\n"
            )

            if chunk_id % 10000 == 0:

                print(
                    f"Encoded "
                    f"{chunk_id}/"
                    f"{len(x)}"
                )

print(
    "\nREC Encoding Complete"
)

print(
    "\nCompressed File Saved:"
)

print(
    OUTPUT_FILE
)