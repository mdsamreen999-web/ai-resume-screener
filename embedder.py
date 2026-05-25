from sentence_transformers import SentenceTransformer
import numpy as np


class EmbedderService:
    """Service for creating text embeddings using sentence-transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedder with specified model.
        
        Args:
            model_name: Model name from sentence-transformers
        """
        try:
            self.model = SentenceTransformer(model_name, device='cpu')
            self.model_name = model_name
        except Exception as e:
            raise Exception(f"Error loading embedding model: {str(e)}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Create embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            np.ndarray: Embedding vector
        """
        try:
            if text is None or len(text) == 0 or not text.strip():
                raise ValueError("Text cannot be empty")
            
            embedding = self.model.encode(
                text, 
                convert_to_numpy=True,
                show_progress_bar=False
            )
            embedding = np.asarray(embedding, dtype=np.float32).flatten()
            return embedding
        except Exception as e:
            raise Exception(f"Error embedding text: {str(e)}")
    
    def embed_texts(self, texts: list) -> np.ndarray:
        """
        Create embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            np.ndarray: Matrix of embedding vectors
        """
        try:
            if texts is None or len(texts) == 0:
                raise ValueError("Texts list cannot be empty")
            
            embeddings = self.model.encode(
                texts, 
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=32
            )
            embeddings = np.asarray(embeddings, dtype=np.float32)
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            return embeddings
        except Exception as e:
            raise Exception(f"Error embedding texts: {str(e)}")
    
    def get_embedding_dimension(self) -> int:
        """
        Get dimension of embeddings produced by this model.
        
        Returns:
            int: Embedding dimension
        """
        try:
            sample_embedding = self.embed_text("sample")
            return len(sample_embedding)
        except Exception as e:
            raise Exception(f"Error getting embedding dimension: {str(e)}")
