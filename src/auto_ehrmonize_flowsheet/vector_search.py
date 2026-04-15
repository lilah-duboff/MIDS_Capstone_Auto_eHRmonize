import pandas as pd
import numpy as np
from pathlib import Path

import chromadb
from chromadb.config import Settings
import h5py

from auto_ehrmonize_flowsheet.distances import wasserstein_1d_distance
from auto_ehrmonize_flowsheet.config import (
    BASE_DATA_DIR,
    VECTOR_DATABASE_DIR,
    HDF5_VALUE_EMBEDDINGS_PATH,
)


class VectorStore:
    def __init__(
        self,
        base_dir=BASE_DATA_DIR,
        vector_db_path=VECTOR_DATABASE_DIR,
        h5_path=HDF5_VALUE_EMBEDDINGS_PATH,
    ):
        self.base_dir = Path(base_dir)
        self.chroma_dir = Path(vector_db_path)
        self.h5_path = Path(h5_path)

        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.label_col = self.client.get_or_create_collection(
            name="label_embeddings",
            metadata={"hnsw:space": "cosine"},
        )

    def _get_vec(self, label: str, source: str) -> np.ndarray | None:
        key = f"{source}::{label}".replace("/", "_")
        with h5py.File(self.h5_path, "r") as f:
            if key not in f:
                return None
            return f[key][:]

    def ingest(self, ids, embeddings, metadatas):
        BATCH = 256
        for start in range(0, len(ids), BATCH):
            sl = slice(start, start + BATCH)
            self.label_col.upsert(
                ids=ids[sl],
                embeddings=embeddings[sl],
                metadatas=metadatas[sl],
            )
        print(f"Ingested {len(ids)} label embeddings into ChromaDB")

    def _ann_search(self, label_embedding, source, label, base_top_k, label_sim_min):
        emb = np.asarray(label_embedding, dtype=np.float32).flatten().tolist()

        ann_res = self.label_col.query(
            query_embeddings=[emb],
            n_results=base_top_k + 1,
            include=["metadatas", "distances"],
        )

        candidates = []
        for meta, dist in zip(ann_res["metadatas"][0], ann_res["distances"][0]):
            if source and meta["label"] == label and meta["source"] == source:
                continue
            sim = 1 - dist
            if label_sim_min is not None and sim < label_sim_min:
                continue
            candidates.append((meta, sim))

        return candidates[:base_top_k]

    def _rank_candidates(self, candidates, value_embedding, distance_fn, final_top_k):
        results = []
        for meta, label_sim in candidates:
            C = self._get_vec(meta["label"], meta["source"])
            if C is None:
                continue
            d = distance_fn(value_embedding, C)
            results.append(
                {
                    "label": meta["label"],
                    "category": meta["category"],
                    "source": meta["source"],
                    "genarilzed_label": meta.get("generalized_label", None),
                    "generalized_category": meta.get("generalized_class", None),
                    "generalized_domain": meta.get("generalized_domain", None),
                    "label_sim": round(label_sim, 4),
                    "swd": round(d, 4),
                    "value_sim": round(1 / (1 + d), 4),
                }
            )

        results.sort(key=lambda x: x["swd"])
        return pd.DataFrame(results).head(final_top_k)

    def search(
        self,
        label_embedding: list[float],
        value_embedding: np.ndarray,
        label: str,
        source: str = None,
        base_top_k: int = 20,
        final_top_k: int = 10,
        label_sim_min: float = None,
        distance_fn: callable = wasserstein_1d_distance,
    ) -> pd.DataFrame:
        if not self.h5_path.exists():
            raise FileNotFoundError(
                f"HDF5 file not found at {self.h5_path}. "
                f"Run 'ehrmonize setup --token <HF_TOKEN> --repo-id <repo>' first."
            )

        candidates = self._ann_search(
            label_embedding, source, label, base_top_k, label_sim_min
        )
        return self._rank_candidates(
            candidates, value_embedding, distance_fn, final_top_k
        )

    def stats(self):
        return {"label_embeddings": self.label_col.count()}
