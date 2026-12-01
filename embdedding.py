
from sentence_transformers import SentenceTransformer
from sklearn.base import BaseEstimator, TransformerMixin


class EmbeddingTransformer(TransformerMixin, BaseEstimator):
    def __init__(
        self, 
        verbose: bool = False,
        **kwargs,
    ):
        self.verbose = verbose

        self.embedding_model = SentenceTransformer(**kwargs)
        self.embedding_model.eval()

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        embeddings = self.embedding_model.encode(
            X, 
            show_progress_bar=self.verbose,
            normalize_embeddings=True
        )
        return embeddings