"""
AutoEHRmonize — single-class interface for clinical flowsheet harmonization.

Usage:
    from auto_ehrmonize_flowsheet import AutoEHRmonizeFlowsheet

    harmonizer = AutoEHRmonizeFlowsheet("data/test_data.csv")
    results = harmonizer.harmonize("Heart Rate")
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from auto_ehrmonize_flowsheet.data_handler import DataHandler
from auto_ehrmonize_flowsheet.embedder import Embedder
from auto_ehrmonize_flowsheet.vector_search import VectorStore


class AutoEHRmonizeFlowsheet:
    """End-to-end clinical flowsheet label harmonization."""

    def __init__(
        self,
        data: Union[str, Path, pd.DataFrame],
        label_col: str = "label",
        value_col: str = "value",
        sample_k: int = 500,
        source: Optional[str] = None,
        label_sim_min: float = 0.5,
        base_top_k: int = 20,
        final_top_k: int = 10,
    ):
        self.label_col = label_col
        self.value_col = value_col
        self.source = source
        self.label_sim_min = label_sim_min
        self.base_top_k = base_top_k
        self.final_top_k = final_top_k

        handler = DataHandler(label_col=label_col, value_cols=[value_col])
        handler.read(data)
        self.sample = handler.sample(k=sample_k, offload=True)

        embedder = Embedder()
        self.sample["label_emb"] = embedder.embed_column(self.sample[label_col])
        self.sample["vec"] = embedder.embed_column(self.sample[value_col])

        self.store = VectorStore()

    def harmonize(self, label: str) -> pd.DataFrame:
        row = self.sample.loc[self.sample[self.label_col] == label]

        if row.empty:
            raise ValueError(f"Label '{label}' not found in dataset.")

        row = row.iloc[0]

        return self.store.search(
            label_embedding=row["label_emb"],
            value_embedding=row["vec"],
            label=row[self.label_col],
            source=self.source,
            base_top_k=self.base_top_k,
            final_top_k=self.final_top_k,
            label_sim_min=self.label_sim_min,
        )
