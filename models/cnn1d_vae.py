import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rec.rejection_sampler import (
    RejectionSampler
)


# =========================================
# RESIDUAL BLOCK
# =========================================

class ResidualBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        dropout=0.2
    ):

        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1
        )

        self.bn1 = nn.BatchNorm1d(
            out_channels
        )

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.bn2 = nn.BatchNorm1d(
            out_channels
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(
            dropout
        )

        self.shortcut = nn.Sequential()

        if (
            stride != 1
            or in_channels != out_channels
        ):

            self.shortcut = nn.Sequential(

                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride
                ),

                nn.BatchNorm1d(
                    out_channels
                )
            )

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)

        out = self.bn1(out)

        out = self.relu(out)

        out = self.dropout(out)

        out = self.conv2(out)

        out = self.bn2(out)

        out += identity

        out = self.relu(out)

        return out


# =========================================
# DEEP RESIDUAL REC CNN1D VAE
# =========================================

class CNN1DVAE(nn.Module):

    def __init__(
        self,
        input_channels=6,
        sequence_length=512,
        latent_dim=256
    ):

        super().__init__()

        self.sequence_length = sequence_length

        self.input_channels = input_channels

        self.latent_dim = latent_dim

        # =====================================
        # REC SAMPLER
        # =====================================

        self.rec_sampler = RejectionSampler(
            min_proposals=8,
            max_proposals=256,
            uncertainty_scale=128
        )

        # =====================================
        # ENCODER
        # =====================================

        self.encoder = nn.Sequential(

            ResidualBlock(
                input_channels,
                64,
                stride=2
            ),

            ResidualBlock(
                64,
                128,
                stride=2
            ),

            ResidualBlock(
                128,
                256,
                stride=2
            ),

            ResidualBlock(
                256,
                512,
                stride=2
            ),

            ResidualBlock(
                512,
                512,
                stride=2
            )
        )

        # =====================================
        # REDUCED SEQUENCE LENGTH
        # =====================================

        self.reduced_length = (
            sequence_length // 32
        )

        self.flatten_dim = (
            512 * self.reduced_length
        )

        # =====================================
        # LATENT SPACE
        # =====================================

        self.mu_layer = nn.Linear(
            self.flatten_dim,
            latent_dim
        )

        self.logvar_layer = nn.Linear(
            self.flatten_dim,
            latent_dim
        )

        # =====================================
        # DECODER INPUT
        # =====================================

        self.decoder_input = nn.Linear(
            latent_dim,
            self.flatten_dim
        )

        # =====================================
        # DECODER
        # =====================================

        self.decoder = nn.Sequential(

            nn.ConvTranspose1d(
                512,
                512,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.ConvTranspose1d(
                512,
                256,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.ConvTranspose1d(
                256,
                128,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.ConvTranspose1d(
                128,
                64,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.ConvTranspose1d(
                64,
                input_channels,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.Sigmoid()
        )

    # =====================================
    # ENCODE
    # =====================================

    def encode(self, x):

        h = self.encoder(x)

        h = torch.flatten(
            h,
            start_dim=1
        )

        mu = self.mu_layer(h)

        logvar = self.logvar_layer(h)

        return mu, logvar

    # =====================================
    # DECODE
    # =====================================

    def decode(self, z):

        h = self.decoder_input(z)

        h = h.view(
            -1,
            512,
            self.reduced_length
        )

        reconstruction = self.decoder(h)

        return reconstruction

    # =====================================
    # FORWARD
    # =====================================

    def forward(self, x):

        mu, logvar = self.encode(x)

        # =====================================
        # REC REJECTION SAMPLING
        # =====================================

        (
            z,
            accepted_indices,
            scores,
            num_proposals
        ) = self.rec_sampler(
            mu,
            logvar,
            x
        )

        reconstruction = self.decode(z)

        return (
            reconstruction,
            mu,
            logvar,
            accepted_indices,
            scores,
            num_proposals
        )


# =========================================
# LOSS FUNCTION
# =========================================

def vae_loss(
    reconstruction,
    original,
    mu,
    logvar,
    beta=0.001
):

    recon_loss = F.mse_loss(
        reconstruction,
        original
    )

    kl_loss = -0.5 * torch.mean(
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    total_loss = (
        recon_loss
        + beta * kl_loss
    )

    return (
        total_loss,
        recon_loss,
        kl_loss
    )


# =========================================
# TEST
# =========================================

if __name__ == "__main__":

    DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"\nUsing Device: {DEVICE}\n")

    x = torch.rand(
        2,
        6,
        512
    ).to(DEVICE)

    model = CNN1DVAE(
        input_channels=6,
        sequence_length=512,
        latent_dim=256
    ).to(DEVICE)

    (
        reconstruction,
        mu,
        logvar,
        accepted_indices,
        scores,
        num_proposals
    ) = model(x)

    print("\nInput Shape:")
    print(x.shape)

    print("\nReconstruction Shape:")
    print(reconstruction.shape)

    print("\nMu Shape:")
    print(mu.shape)

    print("\nLogVar Shape:")
    print(logvar.shape)

    print("\nAccepted Indices:")
    print(accepted_indices)

    print("\nScores Shape:")
    print(scores.shape)

    loss, recon, kl = vae_loss(
        reconstruction,
        x,
        mu,
        logvar
    )

    print("\nLosses:\n")

    print(
        "Total Loss:",
        loss.item()
    )

    print(
        "Recon Loss:",
        recon.item()
    )

    print(
        "KL Loss:",
        kl.item()
    )
