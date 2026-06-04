import pandas as pd
import numpy as np
from pathlib import Path


class CSVJSONLoader:

    def __init__(self, data_path):

        self.data_path = Path(data_path)

    def load_file(self):

        suffix = self.data_path.suffix.lower()

        # -----------------------------
        # CSV FILE
        # -----------------------------
        if suffix == ".csv":

            df = pd.read_csv(
                self.data_path,
                low_memory=False
            )

        # -----------------------------
        # XLSX FILE
        # -----------------------------
        elif suffix in [".xlsx", ".xls"]:

            df = pd.read_excel(self.data_path)

        # -----------------------------
        # JSON FILE
        # -----------------------------
        elif suffix == ".json":

            df = pd.read_json(self.data_path)

        else:
            raise ValueError(
                f"Unsupported file format: {suffix}"
            )

        return df

    def get_numerical_data(self):

        df = self.load_file()

        # Keep only numerical columns
        numeric_df = df.select_dtypes(
            include=[np.number]
        )

        # Remove NaN rows
        numeric_df = numeric_df.dropna()

        # Convert to numpy
        data = numeric_df.to_numpy()

        return data


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    loader = CSVJSONLoader(
        project_root / "data" / "raw" / "Duo_008_24-6-25_to_29-7-25.csv"
    )

    data = loader.get_numerical_data()

    print("Data Shape:", data.shape)

    print("\nFirst 5 Rows:\n")

    print(data[:5])
