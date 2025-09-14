"""
Vector store implementation using FAISS for semantic search
"""

import numpy as np
import faiss
import pickle
import os
from typing import List, Dict, Tuple
import config

# Try to use sentence-transformers, fallback to TF-IDF
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

class VectorStore:
    def __init__(self, embedding_model: str = None):
        self.embedding_model = embedding_model or config.EMBEDDING_MODEL
        self.index = None
        self.chunks = []
        self.dimension = 384  # all-MiniLM-L6-v2 dimension
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.model = SentenceTransformer(self.embedding_model)
                print(f"Using sentence-transformers model: {self.embedding_model}")
            except Exception as e:
                print(f"Failed to load sentence-transformers model: {e}")
                print("Falling back to TF-IDF embeddings")
                self.model = None
        else:
            print("sentence-transformers not available, using TF-IDF embeddings")
            self.model = None
        
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """Create embeddings for a list of texts"""
        if self.model:
            return self._create_sentence_transformer_embeddings(texts)
        else:
            return self._create_simple_embeddings(texts)
    
    def _create_sentence_transformer_embeddings(self, texts: List[str]) -> np.ndarray:
        """Create embeddings using sentence-transformers"""
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.astype(np.float32)
    
    def _create_simple_embeddings(self, texts: List[str]) -> np.ndarray:
        """Create simple bag-of-words based embeddings as fallback"""
        import re
        from collections import Counter
        
        # Simple preprocessing
        def preprocess(text):
            # Convert to lowercase and remove special characters
            text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
            return text.split()
        
        # Create vocabulary
        all_words = []
        for text in texts:
            words = preprocess(text)
            all_words.extend(words)
        
        # Get most common words (vocabulary)
        word_counts = Counter(all_words)
        vocab = {word: idx for idx, word in enumerate(word_counts.most_common(1000))}
        
        # Create embeddings
        embeddings = []
        for text in texts:
            words = preprocess(text)
            embedding = np.zeros(self.dimension)
            
            # Simple bag-of-words with tf-idf-like weighting
            word_counts = Counter(words)
            total_words = len(words)
            
            for word, count in word_counts.items():
                if word in vocab:
                    idx = vocab[word] % self.dimension  # Map to embedding dimension
                    tf = count / total_words
                    idf = np.log(len(texts) / (sum(1 for t in texts if word in preprocess(t)) + 1))
                    embedding[idx] = tf * idf
            
            embeddings.append(embedding)
        
        return np.array(embeddings, dtype=np.float32)
    
    def build_index(self, chunks: List[Dict]):
        """Build FAISS index from chunks"""
        print(f"Building vector index from {len(chunks)} chunks...")
        
        self.chunks = chunks
        texts = [chunk['text'] for chunk in chunks]
        
        # Create embeddings
        embeddings = self.create_embeddings(texts)
        self.dimension = embeddings.shape[1]
        
        # Create FAISS index
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add embeddings to index
        self.index.add(embeddings.astype('float32'))
        
        print(f"Index built with {self.index.ntotal} vectors")
    
    def search(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """Search for similar chunks"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        top_k = top_k or config.TOP_K
        
        # Create query embedding
        query_embedding = self.create_embeddings([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Return results with metadata
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def search_by_company(self, query: str, company: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """Search for chunks from a specific company"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        top_k = top_k or config.TOP_K
        
        # Filter chunks by company
        company_chunks = [i for i, chunk in enumerate(self.chunks) if chunk['company'] == company]
        
        if not company_chunks:
            return []
        
        # Create query embedding
        query_embedding = self.create_embeddings([query])
        faiss.normalize_L2(query_embedding)
        
        # Search only in company chunks
        results = []
        for chunk_idx in company_chunks:
            chunk_embedding = self.create_embeddings([self.chunks[chunk_idx]['text']])
            faiss.normalize_L2(chunk_embedding)
            
            # Calculate similarity - ensure we get meaningful scores
            similarity = np.dot(query_embedding[0], chunk_embedding[0])
            # Add a small base score to avoid 0.000 scores
            similarity = max(similarity, 0.1) if similarity > 0 else 0.1
            results.append((self.chunks[chunk_idx], float(similarity)))
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
    
    def search_by_year(self, query: str, year: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """Search for chunks from a specific year"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        top_k = top_k or config.TOP_K
        
        # Filter chunks by year
        year_chunks = [i for i, chunk in enumerate(self.chunks) if chunk['year'] == year]
        
        if not year_chunks:
            return []
        
        # Create query embedding
        query_embedding = self.create_embeddings([query])
        faiss.normalize_L2(query_embedding)
        
        # Search only in year chunks
        results = []
        for chunk_idx in year_chunks:
            chunk_embedding = self.create_embeddings([self.chunks[chunk_idx]['text']])
            faiss.normalize_L2(chunk_embedding)
            
            # Calculate similarity - ensure we get meaningful scores
            similarity = np.dot(query_embedding[0], chunk_embedding[0])
            similarity = max(similarity, 0.1) if similarity > 0 else 0.1
            results.append((self.chunks[chunk_idx], float(similarity)))
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
    
    def search_by_company_and_year(self, query: str, company: str, year: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        """Search for chunks from a specific company and year"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        top_k = top_k or config.TOP_K
        
        # Filter chunks by company and year
        filtered_chunks = [i for i, chunk in enumerate(self.chunks) 
                          if chunk['company'] == company and chunk['year'] == year]
        
        if not filtered_chunks:
            return []
        
        # Create query embedding
        query_embedding = self.create_embeddings([query])
        faiss.normalize_L2(query_embedding)
        
        # Search only in filtered chunks
        results = []
        for chunk_idx in filtered_chunks:
            chunk_embedding = self.create_embeddings([self.chunks[chunk_idx]['text']])
            faiss.normalize_L2(chunk_embedding)
            
            # Calculate similarity - ensure we get meaningful scores
            similarity = np.dot(query_embedding[0], chunk_embedding[0])
            similarity = max(similarity, 0.1) if similarity > 0 else 0.1
            results.append((self.chunks[chunk_idx], float(similarity)))
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
    
    def save_index(self, filepath: str):
        """Save the index and chunks to disk"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.index")
        
        # Save chunks metadata
        with open(f"{filepath}.chunks", 'wb') as f:
            pickle.dump(self.chunks, f)
        
        print(f"Index saved to {filepath}")
    
    def load_index(self, filepath: str):
        """Load the index and chunks from disk"""
        # Load FAISS index
        self.index = faiss.read_index(f"{filepath}.index")
        
        # Load chunks metadata
        with open(f"{filepath}.chunks", 'rb') as f:
            self.chunks = pickle.load(f)
        
        print(f"Index loaded from {filepath}")

def main():
    """Test the vector store"""
    from text_processor import TextProcessor
    
    # Process some sample text
    processor = TextProcessor()
    
    # Create sample chunks
    sample_chunks = [
        {
            'id': 'test_1',
            'text': 'Microsoft reported total revenue of $211 billion in fiscal year 2023.',
            'company': 'MSFT',
            'year': '2023',
            'section': 'item7'
        },
        {
            'id': 'test_2', 
            'text': 'Google\'s advertising revenue was $224 billion in 2023.',
            'company': 'GOOGL',
            'year': '2023',
            'section': 'item7'
        }
    ]
    
    # Build index
    vector_store = VectorStore()
    vector_store.build_index(sample_chunks)
    
    # Test search
    results = vector_store.search("Microsoft revenue 2023")
    print("Search results:")
    for chunk, score in results:
        print(f"Score: {score:.3f} - {chunk['text']}")

if __name__ == "__main__":
    main()
