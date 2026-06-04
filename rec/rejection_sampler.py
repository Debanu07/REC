import torch
import torch.nn as nn


class RejectionSampler(nn.Module):

    def __init__(
        self,
        min_proposals=8,
        max_proposals=256,
        uncertainty_scale=128
    ):

        super().__init__()

        self.min_proposals = min_proposals
        self.max_proposals = max_proposals
        self.uncertainty_scale = uncertainty_scale

    # ==========================================
    # DYNAMIC PROPOSAL COUNT
    # ==========================================

    def compute_num_proposals(
        self,
        std,
        x
    ):

        latent_uncertainty = torch.mean(
            std,
            dim=1
        )

        signal_variance = torch.var(
            x,
            dim=(1, 2)
        )

        change_rate = torch.mean(
            torch.abs(
                x[:, :, 1:] - x[:, :, :-1]
            ),
            dim=(1, 2)
        )

        uncertainty = (
            0.2 * self._normalize(latent_uncertainty)
            + 0.3 * self._normalize(signal_variance)
            + 0.5 * self._normalize(change_rate)
        )

        proposal_counts = (
            self.min_proposals
            + uncertainty
            * (
                self.max_proposals
                - self.min_proposals
            )
        )

        proposal_counts = torch.clamp(
            proposal_counts.round().long(),
            min=self.min_proposals,
            max=self.max_proposals
        )

        return proposal_counts

    # ==========================================
    # NORMALIZATION
    # ==========================================

    @staticmethod
    def _normalize(values):

        return (
            values - values.min()
        ) / (
            values.max()
            - values.min()
            + 1e-8
        )

    # ==========================================
    # FORWARD
    # ==========================================

    def forward(
        self,
        mu,
        logvar,
        x
    ):

        std = torch.exp(
            0.5 * logvar
        )

        batch_size = mu.shape[0]
        latent_dim = mu.shape[1]

        proposal_counts = self.compute_num_proposals(
            std,
            x
        )

        max_count = int(
            proposal_counts.max().item()
        )

        accepted_samples = []
        accepted_indices = []
        all_scores = []

        for i in range(batch_size):

            num_proposals = int(
                proposal_counts[i].item()
            )

            eps = torch.randn(
                num_proposals,
                latent_dim,
                device=mu.device
            )

            proposals = (
                mu[i].unsqueeze(0)
                + eps * std[i].unsqueeze(0)
            )

            distances = torch.norm(
                proposals - mu[i].unsqueeze(0),
                dim=-1
            )

            scores = torch.exp(
                -distances
            )

            accepted = False

            for j in range(num_proposals):

                random_threshold = torch.rand(
                    1,
                    device=mu.device
                )

                if scores[j] > random_threshold:

                    accepted_samples.append(
                        proposals[j]
                    )

                    accepted_indices.append(j)

                    accepted = True

                    break

            if not accepted:

                best_index = torch.argmax(
                    scores
                )

                accepted_samples.append(
                    proposals[best_index]
                )

                accepted_indices.append(
                    best_index.item()
                )

            padded_scores = torch.full(
                (max_count,),
                float("nan"),
                device=mu.device
            )

            padded_scores[:num_proposals] = scores

            all_scores.append(
                padded_scores
            )

        accepted_samples = torch.stack(
            accepted_samples
        )

        all_scores = torch.stack(
            all_scores
        )

        return (
            accepted_samples,
            accepted_indices,
            all_scores,
            proposal_counts.tolist()
        )


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    batch_size = 4
    latent_dim = 256

    mu = torch.randn(
        batch_size,
        latent_dim
    )

    logvar = torch.randn(
        batch_size,
        latent_dim
    )

    x = torch.rand(
        batch_size,
        6,
        512
    )

    sampler = RejectionSampler()

    (
        accepted_z,
        accepted_indices,
        scores,
        proposal_counts
    ) = sampler(
        mu,
        logvar,
        x
    )

    print("\nAccepted Shape:")
    print(accepted_z.shape)

    print("\nAccepted Indices:")
    print(accepted_indices)

    print("\nScores Shape:")
    print(scores.shape)

    print("\nDynamic Proposal Counts:")
    print(proposal_counts)
