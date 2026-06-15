import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(PROJECT_ROOT))

from rec.binary_rejection_sampler import (
    BinaryRejectionSampler
)


class RECEncoder:

    def __init__(
        self,
        latent_dim=64,
        num_proposals=64
    ):

        self.sampler = (
            BinaryRejectionSampler(
                latent_dim=latent_dim,
                num_proposals=num_proposals
            )
        )

    def encode(
        self,
        mu,
        chunk_id
    ):

        result = self.sampler.sample(
            mu=mu,
            seed=chunk_id
        )

        return {

            "accepted_index":
                result["accepted_index"],

            "seed":
                chunk_id,

            "proposal_count":
                result["proposal_count"],

            "acceptance_rate":
                result["acceptance_rate"]
        }


if __name__ == "__main__":

    import torch

    latent_dim = 64

    mu = torch.randn(
        latent_dim
    )

    rec_encoder = RECEncoder(
        latent_dim=latent_dim,
        num_proposals=64
    )

    result = rec_encoder.encode(
        mu,
        chunk_id=0
    )

    print(
        "\nAccepted Index:"
    )

    print(
        result["accepted_index"]
    )

    print(
        "\nSeed:"
    )

    print(
        result["seed"]
    )

    print(
        "\nProposal Count:"
    )

    print(
        result["proposal_count"]
    )

    print(
        "\nAcceptance Rate:"
    )

    print(
        result["acceptance_rate"]
    )