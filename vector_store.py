import faiss
import numpy as np
from typing import List, Tuple

class FaissIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.id_to_meta = {}

    def add(self, vectors: List[List[float]], metas: List[dict]):
        arr = np.array(vectors).astype('float32')
        self.index.add(arr)
        base = len(self.id_to_meta)
        for i, m in enumerate(metas):
            self.id_to_meta[base + i] = m

    def search(self, qvec: List[float], top_k: int = 5) -> List[Tuple[int, float]]:
        q = np.array([qvec]).astype('float32')
        D, I = self.index.search(q, top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            if idx == -1:
                continue
            meta = self.id_to_meta.get(int(idx), {})
            results.append((int(idx), float(dist), meta))
        return results
