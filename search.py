#!/usr/bin/env python3
"""
Search and reranking functionality for RAG system.
Implements baseline vector search and hybrid reranking.
"""

import sqlite3
import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import re


class SearchEngine:
    def __init__(self, db_path: str = "rag_db.sqlite"):
        self.db_path = db_path
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.bm25_index = None
        self.chunks_cache = None
        self._load_chunks_for_bm25()
    
    def _load_chunks_for_bm25(self):
        """Load all chunks and build BM25 index for keyword search."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT chunk_id, text FROM chunks")
        rows = cursor.fetchall()
        conn.close()
        
        if rows:
            self.chunks_cache = {row[0]: row[1] for row in rows}
            # Tokenize for BM25
            tokenized_docs = [self._tokenize(text) for _, text in rows]
            self.bm25_index = BM25Okapi(tokenized_docs)
            self.chunk_ids_order = [row[0] for row in rows]
            print(f"Built BM25 index for {len(rows)} chunks")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25."""
        # Convert to lowercase and split on non-alphanumeric
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def vector_search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Baseline vector similarity search."""
        query_embedding = self.model.encode([query])[0]
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT chunk_id, source_file, page_num, text, embedding 
            FROM chunks
        """)
        
        results = []
        for row in cursor.fetchall():
            chunk_id, source_file, page_num, text, embedding_blob = row
            
            # Convert blob back to numpy array
            embedding = np.frombuffer(embedding_blob, dtype=np.float32)
            
            # Calculate cosine similarity
            similarity = np.dot(query_embedding, embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
            )
            
            results.append({
                'chunk_id': chunk_id,
                'source_file': source_file,
                'page_num': page_num,
                'text': text,
                'vector_score': float(similarity)
            })
        
        conn.close()
        
        # Sort by similarity and return top k
        results.sort(key=lambda x: x['vector_score'], reverse=True)
        return results[:k]
    
    def keyword_search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """BM25-based keyword search."""
        if not self.bm25_index:
            return []
        
        query_tokens = self._tokenize(query)
        bm25_scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top k results
        top_indices = np.argsort(bm25_scores)[::-1][:k]
        
        results = []
        for idx in top_indices:
            chunk_id = self.chunk_ids_order[idx]
            bm25_score = bm25_scores[idx]
            
            if bm25_score > 0:  # Only include non-zero scores
                # Get full chunk data
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT source_file, page_num, text 
                    FROM chunks WHERE chunk_id = ?
                """, (chunk_id,))
                row = cursor.fetchone()
                conn.close()
                
                if row:
                    results.append({
                        'chunk_id': chunk_id,
                        'source_file': row[0],
                        'page_num': row[1],
                        'text': row[2],
                        'bm25_score': float(bm25_score)
                    })
        
        return results
    
    def hybrid_search(self, query: str, k: int = 10, alpha: float = 0.6) -> List[Dict[str, Any]]:
        """Hybrid search combining vector and keyword search."""
        # Get candidates from both methods
        vector_results = self.vector_search(query, k * 2)
        keyword_results = self.keyword_search(query, k * 2)
        
        # Combine results by chunk_id
        combined_results = {}
        
        # Add vector results
        vector_scores = [r['vector_score'] for r in vector_results]
        if vector_scores:
            max_vector = max(vector_scores)
            min_vector = min(vector_scores)
            vector_range = max_vector - min_vector if max_vector != min_vector else 1
        
        for result in vector_results:
            chunk_id = result['chunk_id']
            # Normalize vector score to 0-1
            normalized_vector = (result['vector_score'] - min_vector) / vector_range if vector_range > 0 else 0
            
            combined_results[chunk_id] = {
                **result,
                'normalized_vector_score': normalized_vector,
                'normalized_bm25_score': 0.0
            }
        
        # Add keyword results
        bm25_scores = [r['bm25_score'] for r in keyword_results]
        if bm25_scores:
            max_bm25 = max(bm25_scores)
            min_bm25 = min(bm25_scores)
            bm25_range = max_bm25 - min_bm25 if max_bm25 != min_bm25 else 1
        
        for result in keyword_results:
            chunk_id = result['chunk_id']
            # Normalize BM25 score to 0-1
            normalized_bm25 = (result['bm25_score'] - min_bm25) / bm25_range if bm25_range > 0 else 0
            
            if chunk_id in combined_results:
                combined_results[chunk_id]['normalized_bm25_score'] = normalized_bm25
                combined_results[chunk_id]['bm25_score'] = result['bm25_score']
            else:
                # Get vector score for this chunk
                vector_score = self._get_vector_score(query, result['text'])
                normalized_vector = (vector_score - min_vector) / vector_range if vector_range > 0 else 0
                
                combined_results[chunk_id] = {
                    **result,
                    'vector_score': vector_score,
                    'normalized_vector_score': normalized_vector,
                    'normalized_bm25_score': normalized_bm25
                }
        
        # Calculate hybrid scores
        final_results = []
        for chunk_data in combined_results.values():
            hybrid_score = (
                alpha * chunk_data['normalized_vector_score'] + 
                (1 - alpha) * chunk_data['normalized_bm25_score']
            )
            chunk_data['hybrid_score'] = hybrid_score
            final_results.append(chunk_data)
        
        # Sort by hybrid score and return top k
        final_results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        return final_results[:k]
    
    def _get_vector_score(self, query: str, text: str) -> float:
        """Calculate vector similarity between query and text."""
        query_embedding = self.model.encode([query])[0]
        text_embedding = self.model.encode([text])[0]
        
        similarity = np.dot(query_embedding, text_embedding) / (
            np.linalg.norm(query_embedding) * np.linalg.norm(text_embedding)
        )
        return float(similarity)
    
    def search(self, query: str, k: int = 5, mode: str = "baseline") -> List[Dict[str, Any]]:
        """Main search interface."""
        if mode == "baseline":
            results = self.vector_search(query, k)
            # Add score field for consistency
            for result in results:
                result['score'] = result['vector_score']
        elif mode == "keyword":
            results = self.keyword_search(query, k)
            for result in results:
                result['score'] = result['bm25_score']
        elif mode == "hybrid":
            results = self.hybrid_search(query, k)
            for result in results:
                result['score'] = result['hybrid_score']
        else:
            raise ValueError(f"Unknown search mode: {mode}")
        
        return results


if __name__ == "__main__":
    # Test the search engine
    engine = SearchEngine()
    
    test_query = "safety relay"
    print(f"Testing search for: '{test_query}'")
    
    for mode in ["baseline", "keyword", "hybrid"]:
        print(f"\n{mode.upper()} SEARCH:")
        results = engine.search(test_query, k=3, mode=mode)
        for i, result in enumerate(results, 1):
            print(f"{i}. Score: {result['score']:.3f} | {result['source_file']} p{result['page_num']}")
            print(f"   {result['text'][:100]}...")