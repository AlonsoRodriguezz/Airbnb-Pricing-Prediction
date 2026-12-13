from pathlib import Path
import pandas as pd

class Loader:
    def __init__(self, file_path):
        self.file_path = Path(file_path)
        pass

    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(self.file_path)