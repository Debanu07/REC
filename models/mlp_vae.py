import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPVAE(nn.Module):

    def __init__(
        self,
        input_dim=128,
        hidden_dim=256,
        latent_dim=32
    ):

        super().__init__()

        # -----------------------------------
        # Encoder
        # -----------------------------------

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # -----------------------------------
        # Latent Space
        # -----------------------------------

        self.mu_layer = nn.Linear(
            hidden_dim // 2,
            latent_dim
        )

        self.logvar_layer = nn.Linear(
            hidden_dim // 2,
            latent_dim
        )

        # -----------------------------------
        # Decoder
        # -----------------------------------

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),

            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, input_dim),

            nn.Sigmoid()
        )

    # -----------------------------------
    # Encoder Forward
    # -----------------------------------

    def encode(self, x):

        h = self.encoder(x)

        mu = self.mu_layer(h)

        logvar = self.logvar_layer(h)

        return mu, logvar

    # -----------------------------------
    # Reparameterization Trick
    # -----------------------------------

    def reparameterize(
        self,
        mu,
        logvar
    ):

        std = torch.exp(
            0.5 * logvar
        )

        eps = torch.randn_like(std)

        z = mu + eps * std

        return z

    # -----------------------------------
    # Decoder Forward
    # -----------------------------------

    def decode(self, z):

        reconstruction = self.decoder(z)

        return reconstruction

    # -----------------------------------
    # Full Forward Pass
    # -----------------------------------

    def forward(self, x):

        mu, logvar = self.encode(x)

        z = self.reparameterize(
            mu,
            logvar
        )

        reconstruction = self.decode(z)

        return reconstruction, mu, logvar


# ---------------------------------------
# VAE LOSS FUNCTION
# ---------------------------------------

def vae_loss(
    reconstruction,
    original,
    mu,
    logvar
):

    # Reconstruction Loss
    recon_loss = F.mse_loss(
        reconstruction,
        original
    )

    # KL Divergence Loss
    kl_loss = -0.5 * torch.mean(
        1 + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    total_loss = (
        recon_loss + kl_loss
    )

    return (
        total_loss,
        recon_loss,
        kl_loss
    )


# ---------------------------------------
# TESTING
# ---------------------------------------

if __name__ == "__main__":

    # -----------------------------------
    # Dummy Input
    # -----------------------------------

    # Batch Size = 4
    # Window Size = 128

    x = torch.rand(4, 128)

    # -----------------------------------
    # Model
    # -----------------------------------

    model = MLPVAE(
        input_dim=128,
        hidden_dim=256,
        latent_dim=32
    )

    # -----------------------------------
    # Forward Pass
    # -----------------------------------

    reconstruction, mu, logvar = model(x)

    # -----------------------------------
    # Print Shapes
    # -----------------------------------

    print("\nInput Shape:")

    print(x.shape)

    print("\nReconstruction Shape:")

    print(reconstruction.shape)

    print("\nMu Shape:")

    print(mu.shape)

    print("\nLogVar Shape:")

    print(logvar.shape)

    # -----------------------------------
    # Loss
    # -----------------------------------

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
        "Reconstruction Loss:",
        recon.item()
    )

    print(
        "KL Loss:",
        kl.item()
    )
