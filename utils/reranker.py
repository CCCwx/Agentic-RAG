"""BGE relevance scoring for retrieval and CRAG evaluation."""
from typing import List, Tuple
import math
from model.weights import model_path
from utils.config_handler import rag_conf


def _sigmoid(x: float) -> float:
    """Map raw score to [0, 1] for threshold comparison."""
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class RerankerService:
    """Score query-document pairs with BAAI/bge-reranker."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or rag_conf["reranker_model_name"]
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from FlagEmbedding import FlagReranker
            path = self.model_name
            if path == rag_conf["reranker_model_name"]:
                path = model_path(path, rag_conf["reranker_revision"])
            self._model = FlagReranker(
                path,
                use_fp16=True,
            )
        return self._model

    def compute_scores(
        self,
        pairs: List[Tuple[str, str]],
        normalize: bool = True,
    ) -> List[float]:
        """
        :param pairs: list of (query, document) pairs.
        :param normalize: if True, map raw scores to [0,1] via sigmoid for CRAG thresholds.
        :return: list of scores, same order as pairs.
        """
        if not pairs:
            return []
        # FlagReranker.compute_score expects list of [query, doc] or list of pairs
        list_pairs = [[a, b] for a, b in pairs]
        raw = self.model.compute_score(list_pairs)
        if isinstance(raw, (int, float)):
            raw = [raw]
        if normalize:
            return [_sigmoid(float(s)) for s in raw]
        return [float(s) for s in raw]

    def crag_max_score(self, query: str, doc_texts: List[str]) -> float:
        """
        Stage 2 CRAG: max score over (query, doc) for each doc.
        :return: max of normalized scores in [0,1].
        """
        if not doc_texts:
            return 0.0
        pairs = [(query, d) for d in doc_texts]
        scores = self.compute_scores(pairs, normalize=True)
        return max(scores)
