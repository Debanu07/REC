import numpy as np


class EvaluationMetrics:

    # ====================================
    # MEAN SQUARED ERROR
    # ====================================

    @staticmethod
    def mse(
        original,
        reconstructed
    ):

        return np.mean(
            (original - reconstructed) ** 2
        )

    # ====================================
    # ROOT MEAN SQUARED ERROR
    # ====================================

    @staticmethod
    def rmse(
        original,
        reconstructed
    ):

        mse_value = EvaluationMetrics.mse(
            original,
            reconstructed
        )

        return np.sqrt(
            mse_value
        )

    # ====================================
    # MEAN ABSOLUTE ERROR
    # ====================================

    @staticmethod
    def mae(
        original,
        reconstructed
    ):

        return np.mean(
            np.abs(
                original - reconstructed
            )
        )

    # ====================================
    # COMPRESSION RATIO
    # ====================================

    @staticmethod
    def compression_ratio(
        original_shape,
        latent_shape
    ):

        original_size = np.prod(
            original_shape
        )

        latent_size = np.prod(
            latent_shape
        )

        ratio = (
            original_size
            / latent_size
        )

        return ratio

    # ====================================
    # BANDWIDTH SAVINGS
    # ====================================

    @staticmethod
    def bandwidth_savings(
        original_shape,
        latent_shape
    ):

        original_size = np.prod(
            original_shape
        )

        latent_size = np.prod(
            latent_shape
        )

        saved = (
            (
                original_size
                - latent_size
            )
            / original_size
        ) * 100

        return saved

    # ====================================
    # ACCEPTANCE RATE
    # ====================================

    @staticmethod
    def acceptance_rate(
        accepted_indices,
        num_proposals
    ):

        accepted = len(
            accepted_indices
        )

        if np.isscalar(num_proposals):

            total = (
                accepted
                * num_proposals
            )

        else:

            total = np.sum(
                np.array(num_proposals)
            )

        if total == 0:

            return 0

        rate = (
            accepted
            / total
        ) * 100

        return rate

    # ====================================
    # PROPOSAL COUNT SUMMARY
    # ====================================

    @staticmethod
    def proposal_count_summary(
        num_proposals
    ):

        if np.isscalar(num_proposals):

            return (
                num_proposals,
                num_proposals,
                num_proposals
            )

        proposal_counts = np.array(
            num_proposals
        )

        return (
            float(np.mean(proposal_counts)),
            int(np.min(proposal_counts)),
            int(np.max(proposal_counts))
        )

    # ====================================
    # AVERAGE ACCEPTED INDEX
    # ====================================

    @staticmethod
    def average_accepted_index(
        accepted_indices
    ):

        return np.mean(
            accepted_indices
        )

    # ====================================
    # LATENT EFFICIENCY
    # ====================================

    @staticmethod
    def latent_efficiency(
        reconstruction_error,
        compression_ratio
    ):

        efficiency = (
            compression_ratio
            / (
                reconstruction_error
                + 1e-8
            )
        )

        return efficiency

    # ====================================
    # SUMMARY REPORT
    # ====================================

    @staticmethod
    def generate_summary(
        original,
        reconstructed,
        accepted_indices,
        latent_shape,
        num_proposals=64
    ):

        mse = EvaluationMetrics.mse(
            original,
            reconstructed
        )

        rmse = EvaluationMetrics.rmse(
            original,
            reconstructed
        )

        mae = EvaluationMetrics.mae(
            original,
            reconstructed
        )

        compression = (
            EvaluationMetrics.compression_ratio(
                original.shape,
                latent_shape
            )
        )

        bandwidth = (
            EvaluationMetrics.bandwidth_savings(
                original.shape,
                latent_shape
            )
        )

        acceptance = (
            EvaluationMetrics.acceptance_rate(
                accepted_indices,
                num_proposals
            )
        )

        (
            avg_proposals,
            min_proposals,
            max_proposals
        ) = EvaluationMetrics.proposal_count_summary(
            num_proposals
        )

        avg_index = (
            EvaluationMetrics.average_accepted_index(
                accepted_indices
            )
        )

        efficiency = (
            EvaluationMetrics.latent_efficiency(
                mse,
                compression
            )
        )

        summary = {

            "MSE": mse,

            "RMSE": rmse,

            "MAE": mae,

            "Compression Ratio": compression,

            "Bandwidth Savings (%)": bandwidth,

            "Acceptance Rate (%)": acceptance,

            "Average Proposal Count": avg_proposals,

            "Minimum Proposal Count": min_proposals,

            "Maximum Proposal Count": max_proposals,

            "Average Accepted Index": avg_index,

            "Latent Efficiency": efficiency,

        }

        return summary
