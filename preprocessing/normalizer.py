import numpy as np


class DataNormalizer:

    def __init__(self):

        self.min_vals = None
        self.max_vals = None

    def fit_transform(self, data):

        self.min_vals = np.min(data, axis=0)
        self.max_vals = np.max(data, axis=0)

        normalized = (
            (data - self.min_vals)
            /
            (self.max_vals - self.min_vals + 1e-8)
        )

        return normalized

    def inverse_transform(self, normalized_data):

        original = (
            normalized_data
            *
            (self.max_vals - self.min_vals + 1e-8)
        ) + self.min_vals

        return original


if __name__ == "__main__":

    # Dummy example
    sample_data = np.array([
        [10, 100],
        [20, 200],
        [30, 300]
    ])

    normalizer = DataNormalizer()

    normalized = normalizer.fit_transform(
        sample_data
    )

    restored = normalizer.inverse_transform(
        normalized
    )

    print("Original Data:\n")
    print(sample_data)

    print("\nNormalized Data:\n")
    print(normalized)

    print("\nRestored Data:\n")
    print(restored)

