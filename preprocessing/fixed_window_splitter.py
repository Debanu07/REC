import numpy as np


class FixedWindowSplitter:

    def __init__(self, window_size=32):

        self.window_size = window_size

    def split(self, data):

        windows = []

        total_length = len(data)

        for i in range(
            0,
            total_length - self.window_size + 1,
            self.window_size
        ):

            window = data[
                i : i + self.window_size
            ]

            windows.append(window)

        return np.array(windows)


if __name__ == "__main__":

    # Dummy sequential data
    sample_data = np.arange(1, 1000)

    splitter = FixedWindowSplitter(
        window_size=128
    )

    windows = splitter.split(
        sample_data
    )

    print("Original Data:\n")
    print(sample_data)

    print("\nGenerated Windows:\n")

    for i, window in enumerate(windows):

        print(f"Window {i+1}:")

        print(window)

        print()

