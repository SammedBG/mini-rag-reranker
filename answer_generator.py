#!/usr/bin/env python3
"""
Answer generation for RAG system.
Generates extractive answers from retrieved chunks with citations.
"""

import re
from typing import List, Dict, Any, Optional, Tuple


class AnswerGenerator:
    def __init__(self, confidence_threshold: float = 0.3):
        self.confidence_threshold = confidence_threshold
    
    def extract_answer(self, query: str, contexts: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Generate an extractive answer from retrieved contexts.
        Returns None if confidence is below threshold.
        """
        if not contexts:
            return None
        
        # Check if we have sufficient confidence
        top_score = contexts[0]['score']
        if top_score < self.confidence_threshold:
            return {
                'answer': None,
                'reason': f"Insufficient confidence (top score: {top_score:.3f} < {self.confidence_threshold})",
                'contexts': contexts
            }
        
        # Find the best answer span
        answer_text, source_chunks = self._find_best_answer_span(query, contexts)
        
        if not answer_text:
            return {
                'answer': None,
                'reason': "Could not find relevant answer span in retrieved contexts",
                'contexts': contexts
            }
        
        return {
            'answer': answer_text,
            'source_chunks': source_chunks,
            'contexts': contexts
        }
    
    def _find_best_answer_span(self, query: str, contexts: List[Dict[str, Any]]) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        """
        Find the best answer span from contexts.
        Uses simple heuristics to extract relevant sentences.
        """
        query_terms = set(self._extract_key_terms(query.lower()))
        
        best_sentences = []
        source_chunks = []
        
        for context in contexts[:3]:  # Use top 3 contexts
            text = context['text']
            sentences = self._split_into_sentences(text)
            
            for sentence in sentences:
                sentence_lower = sentence.lower()
                
                # Score sentence based on query term overlap
                sentence_terms = set(self._extract_key_terms(sentence_lower))
                overlap = len(query_terms.intersection(sentence_terms))
                
                if overlap > 0:
                    best_sentences.append({
                        'text': sentence.strip(),
                        'score': overlap,
                        'source': context
                    })
        
        if not best_sentences:
            return None, []
        
        # Sort by score and take top sentences
        best_sentences.sort(key=lambda x: x['score'], reverse=True)
        
        # Combine top sentences into answer
        answer_parts = []
        used_sources = []
        
        for sent_data in best_sentences[:2]:  # Use top 2 sentences
            answer_parts.append(sent_data['text'])
            if sent_data['source'] not in used_sources:
                used_sources.append(sent_data['source'])
        
        answer_text = ' '.join(answer_parts)
        
        # Clean up the answer
        answer_text = self._clean_answer_text(answer_text)
        
        return answer_text, used_sources
    
    def _extract_key_terms(self, text: str) -> List[str]:
        """Extract key terms from text (simple tokenization)."""
        # Remove common stop words and extract meaningful terms
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'what', 'when', 'where', 'why', 'how', 'which', 'that', 'this', 'these',
            'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her',
            'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
        }
        
        terms = re.findall(r'\b\w+\b', text.lower())
        return [term for term in terms if term not in stop_words and len(term) > 2]
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    def _clean_answer_text(self, text: str) -> str:
        """Clean up answer text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Ensure proper capitalization
        if text and not text[0].isupper():
            text = text[0].upper() + text[1:]
        
        # Ensure proper ending punctuation
        if text and text[-1] not in '.!?':
            text += '.'
        
        return text.strip()
    
    def format_response(self, query: str, answer_data: Dict[str, Any], reranker_used: str) -> Dict[str, Any]:
        """Format the final response."""
        if answer_data['answer'] is None:
            return {
                'answer': None,
                'reason': answer_data['reason'],
                'contexts': self._format_contexts(answer_data['contexts']),
                'reranker_used': reranker_used
            }
        
        # Format contexts with citations
        formatted_contexts = self._format_contexts(answer_data['contexts'])
        
        # Add citation numbers to answer if we have source chunks
        answer_text = answer_data['answer']
        if 'source_chunks' in answer_data:
            citation_nums = []
            for chunk in answer_data['source_chunks']:
                for i, context in enumerate(answer_data['contexts'], 1):
                    if context['chunk_id'] == chunk['chunk_id']:
                        citation_nums.append(str(i))
                        break
            
            if citation_nums:
                answer_text += f" [{', '.join(citation_nums)}]"
        
        return {
            'answer': answer_text,
            'contexts': formatted_contexts,
            'reranker_used': reranker_used
        }
    
    def _format_contexts(self, contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format contexts for response."""
        formatted = []
        for i, context in enumerate(contexts, 1):
            formatted.append({
                'id': i,
                'text': context['text'][:300] + '...' if len(context['text']) > 300 else context['text'],
                'score': round(context['score'], 3),
                'source': context['source_file'],
                'page': context['page_num']
            })
        return formatted


if __name__ == "__main__":
    # Test answer generation
    generator = AnswerGenerator()
    
    # Mock contexts for testing
    test_contexts = [
        {
            'chunk_id': 'test1',
            'text': 'Safety relays are essential components in industrial safety systems. They monitor safety functions and ensure safe shutdown when hazards are detected.',
            'score': 0.85,
            'source_file': 'safety_guide.pdf',
            'page_num': 5
        },
        {
            'chunk_id': 'test2', 
            'text': 'The safety relay must comply with ISO 13849-1 standards for functional safety.',
            'score': 0.72,
            'source_file': 'iso_standards.pdf',
            'page_num': 12
        }
    ]
    
    query = "What is a safety relay?"
    answer_data = generator.extract_answer(query, test_contexts)
    response = generator.format_response(query, answer_data, "baseline")
    
    print("Test Answer Generation:")
    print(f"Query: {query}")
    print(f"Answer: {response['answer']}")
    print(f"Contexts: {len(response['contexts'])}")