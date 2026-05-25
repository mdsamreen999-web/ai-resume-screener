from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class ScorerService:
    """Service for scoring resume similarity."""
    
    @staticmethod
    def calculate_cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            float: Cosine similarity score between -1 and 1
        """
        try:
            embedding1 = np.asarray(embedding1, dtype=np.float32).flatten()
            embedding2 = np.asarray(embedding2, dtype=np.float32).flatten()
            
            size1 = int(embedding1.size)
            size2 = int(embedding2.size)
            
            if size1 <= 0 or size2 <= 0:
                raise ValueError("Embeddings cannot be empty")
            
            embedding1 = embedding1.reshape(1, -1)
            embedding2 = embedding2.reshape(1, -1)
            
            sim_matrix = cosine_similarity(embedding1, embedding2)
            sim_value = float(sim_matrix[0][0])
            return sim_value
        except Exception as e:
            raise Exception(f"Error calculating cosine similarity: {str(e)}")
    
    @staticmethod
    def similarity_to_percentage(similarity_score: float) -> float:
        """
        Convert cosine similarity score to percentage.
        Normalizes from [-1, 1] range to [0, 100] range.
        
        Args:
            similarity_score: Cosine similarity score
            
        Returns:
            float: Similarity as percentage (0-100)
        """
        try:
            score = float(similarity_score)
            percentage = ((score + 1) / 2) * 100
            result = max(0.0, min(100.0, percentage))
            return float(result)
        except Exception as e:
            raise Exception(f"Error converting to percentage: {str(e)}")
    
    @staticmethod
    def score_candidate(job_embedding: np.ndarray, resume_chunks_embeddings: np.ndarray) -> float:
        """
        Score a candidate based on job description embedding and resume chunk embeddings.
        
        Args:
            job_embedding: Embedding of job description
            resume_chunks_embeddings: Array of resume chunk embeddings
            
        Returns:
            float: Average similarity score as percentage
        """
        try:
            job_embedding = np.array(job_embedding).flatten().astype(np.float32)
            resume_chunks_embeddings = np.array(resume_chunks_embeddings)
            
            num_embeddings = int(resume_chunks_embeddings.shape[0])
            
            if num_embeddings <= 0:
                return 0.0
            
            similarities = []
            for i in range(num_embeddings):
                chunk_emb = np.array(resume_chunks_embeddings[i]).flatten().astype(np.float32)
                similarity = ScorerService.calculate_cosine_similarity(job_embedding, chunk_emb)
                similarity = float(similarity)
                similarities.append(similarity)
            
            avg_similarity = float(np.mean(np.array(similarities)))
            percentage = ScorerService.similarity_to_percentage(avg_similarity)
            return float(percentage)
        except Exception as e:
            raise Exception(f"Error scoring candidate: {str(e)}")
