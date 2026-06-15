from pathlib import Path
import numpy as np


class BitLoader:

    def __init__(self, file_path):

        self.file_path = Path(file_path)

    def load_bits(self):

        if not self.file_path.exists():

            raise FileNotFoundError(
                f"File not found:\n{self.file_path}"
            )

        with open(
            self.file_path,
            "r",
            encoding="utf-8"
        ) as f:

            content = f.read()

        # Remove spaces and line breaks
        content = content.replace(
            "\n",
            ""
        )

        content = content.replace(
            " ",
            ""
        )

        # Keep only 0 and 1
        content = "".join(
            ch for ch in content
            if ch in ["0", "1"]
        )

        bits = np.array(
            [int(bit) for bit in content],
            dtype=np.float32
        )

        return bits


if __name__ == "__main__":

    PROJECT_ROOT = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    BIT_FILE = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "Duo_010_binary.txt"
    )

    print("\nLooking for file:\n")
    print(BIT_FILE)

    loader = BitLoader(
        BIT_FILE
    )

    bits = loader.load_bits()

    print("\nLoaded Successfully")

    print("\nShape:")
    print(bits.shape)

    print("\nFirst 100 Bits:")
    print(bits[:100])

    print(
        "\nTotal Bits:",
        len(bits)
    )