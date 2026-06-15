import numpy as np


class BitChunkSplitter:

    def __init__(
        self,
        chunk_size=1024
    ):

        self.chunk_size = chunk_size

    def split(self, bits):

        total_bits = len(bits)

        usable_bits = (
            total_bits
            //
            self.chunk_size
        ) * self.chunk_size

        bits = bits[:usable_bits]

        chunks = bits.reshape(
            -1,
            self.chunk_size
        )

        return chunks


if __name__ == "__main__":

    bits = np.random.randint(
        0,
        2,
        10000
    )

    splitter = BitChunkSplitter(
        chunk_size=1024
    )

    chunks = splitter.split(
        bits
    )

    print(chunks.shape)