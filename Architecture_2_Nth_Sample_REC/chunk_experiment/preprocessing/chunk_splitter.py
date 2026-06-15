import numpy as np


class ChunkSplitter:

    def __init__(self, chunk_size=128):

        self.chunk_size = chunk_size

    def split(self, data):

        chunks = []

        total_rows = len(data)

        for start in range(
            0,
            total_rows,
            self.chunk_size
        ):

            end = start + self.chunk_size

            chunk = data[start:end]

            # Skip incomplete chunk
            if len(chunk) < self.chunk_size:

                continue

            chunks.append(chunk)

        return np.array(chunks)


if __name__ == "__main__":

    sample_data = np.random.rand(
        1067,
        6
    )

    splitter = ChunkSplitter(
        chunk_size=128
    )

    chunks = splitter.split(
        sample_data
    )

    print("Original Shape:")
    print(sample_data.shape)

    print("\nChunk Shape:")
    print(chunks.shape)