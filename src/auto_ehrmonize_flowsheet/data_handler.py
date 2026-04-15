import pandas as pd
import numpy as np
from pathlib import Path

from auto_ehrmonize_flowsheet.config import RANDOM_STATE, MAX_SAMPLE


class DataHandler:
    def __init__(self, label_col: str = "label", value_cols: str | list[str] = "value"):
        self.label_col = label_col
        self.value_cols = [value_cols] if isinstance(value_cols, str) else value_cols
        self.df = None

    def read(self, source, **kwargs) -> "DataHandler":
        if isinstance(source, pd.DataFrame):
            self.df = source
        elif isinstance(source, (str, Path)):
            path = str(source)
            if path.endswith(".csv"):
                self.df = pd.read_csv(
                    path, usecols=[self.label_col] + self.value_cols, **kwargs
                )
            elif path.endswith(".parquet"):
                self.df = pd.read_parquet(
                    path, columns=[self.label_col] + self.value_cols, **kwargs
                )
            elif path.endswith(".pkl") or path.endswith(".pickle"):
                self.df = pd.read_pickle(path, **kwargs)
            else:
                raise ValueError(f"Unsupported file type: {path}")
        else:
            raise TypeError(f"Expected DataFrame or file path, got {type(source)}")
        return self

    def sample(
        self,
        k: int = MAX_SAMPLE,
        random_state: int = RANDOM_STATE,
        offload: bool = False,
    ) -> pd.DataFrame:
        if self.df is None:
            raise ValueError("Call read() first")

        rng = np.random.default_rng(random_state)
        rows = []
        for label, group in self.df.groupby(self.label_col):
            n = len(group)
            idx = rng.choice(n, size=min(k, n), replace=False)
            sampled = group.iloc[idx]
            row = {self.label_col: label, "n_sampled": len(idx)}
            for col in self.value_cols:
                row[col] = sampled[col].tolist()
            rows.append(row)

        if offload:
            del self.df
            self.df = pd.DataFrame()

        return pd.DataFrame(rows)
