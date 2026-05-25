import faiss
import numpy as np


class RetrieverService:
    """Service for building and searching FAISS index."""
    
    def __init__(self, embedding_dimension: int):
        """
        Initialize retriever with embedding dimension.
        
        Args:
            embedding_dimension: Dimension of embeddings
        """
        try:
            self.embedding_dimension = embedding_dimension
            self.index = faiss.IndexFlatL2(embedding_dimension)
            self.chunks = []
            self.candidate_info = {}
        except Exception as e:
            raise Exception(f"Error initializing FAISS index: {str(e)}")
    
    def add_candidate_chunks(self, candidate_name: str, embeddings: np.ndarray, chunks: list):
        """
        Add resume chunks and embeddings for a candidate.
        
        Args:
            candidate_name: Name of the candidate
            embeddings: Array of embeddings for chunks
            chunks: List of text chunks
        """
        try:
            if len(embeddings) != len(chunks):
                raise ValueError("Number of embeddings must match number of chunks")
            
            if embeddings.dtype != np.float32:
                embeddings = embeddings.astype(np.float32)
            
            start_idx = len(self.chunks)
            self.index.add(embeddings)
            
            for i, chunk in enumerate(chunks):
                self.chunks.append(chunk)
                if candidate_name not in self.candidate_info:
                    self.candidate_info[candidate_name] = []
                self.candidate_info[candidate_name].append({
                    "index": start_idx + i,
                    "chunk": chunk
                })
        except Exception as e:
            raise Exception(f"Error adding candidate chunks: {str(e)}")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> list:
        """
        Search FAISS index for top-k similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            list: List of top-k chunks
        """
        try:
            if self.index.ntotal <= 0:
                raise ValueError("Index is empty")
            
            query_embedding = np.asarray(query_embedding, dtype=np.float32).flatten()
            query_embedding = query_embedding.reshape(1, -1)
            
            k = int(k)
            if k <= 0:
                k = 5
            
            distances, indices = self.index.search(query_embedding, k)
            
            results = []
            for i in range(int(indices.shape[1])):
                idx = int(indices[0, i])
                if idx >= 0 and idx < len(self.chunks):
                    dist = float(distances[0, i])
                    results.append({
                        "chunk": self.chunks[idx],
                        "distance": dist
                    })
            
            return results
        except Exception as e:
            raise Exception(f"Error searching index: {str(e)}")
    
    def get_candidate_top_chunks(self, candidate_name: str, k: int = 5) -> list:
        """
        Get top-k chunks for a specific candidate.
        
        Args:
            candidate_name: Name of the candidate
            k: Number of chunks to return
            
        Returns:
            list: Top-k chunks for the candidate
        """
        try:
            if candidate_name not in self.candidate_info:
                raise ValueError(f"Candidate {candidate_name} not found in index")
            
            candidate_chunks = self.candidate_info[candidate_name][:k]
            return [item["chunk"] for item in candidate_chunks]
        except Exception as e:
            raise Exception(f"Error getting candidate top chunks: {str(e)}")
