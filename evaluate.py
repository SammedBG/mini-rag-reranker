#!/usr/bin/env python3
"""
Evaluation script for RAG system.
Tests different search modes and generates comparison results.
"""

import json
import time
from typing import List, Dict, Any
from search import SearchEngine
from answer_generator import AnswerGenerator


class RAGEvaluator:
    def __init__(self):
        self.search_engine = SearchEngine()
        self.answer_generator = AnswerGenerator()
        
        # Test questions covering different aspects of industrial safety
        self.test_questions = [
            {
                'id': 1,
                'question': 'What is a safety relay?',
                'expected_keywords': ['safety relay', 'monitoring', 'shutdown', 'safety function'],
                'difficulty': 'easy'
            },
            {
                'id': 2,
                'question': 'What are the requirements for Category 3 safety systems?',
                'expected_keywords': ['category 3', 'redundancy', 'monitoring', 'fault detection'],
                'difficulty': 'medium'
            },
            {
                'id': 3,
                'question': 'ISO 13849-1 PLd performance level requirements',
                'expected_keywords': ['ISO 13849-1', 'PLd', 'performance level', 'probability'],
                'difficulty': 'hard'
            },
            {
                'id': 4,
                'question': 'How do light curtains work for machine safety?',
                'expected_keywords': ['light curtain', 'optical', 'beam', 'interruption', 'safety'],
                'difficulty': 'medium'
            },
            {
                'id': 5,
                'question': 'What is the difference between Type A and Type B safety components?',
                'expected_keywords': ['type a', 'type b', 'safety component', 'standard', 'well-tried'],
                'difficulty': 'medium'
            },
            {
                'id': 6,
                'question': 'Emergency stop button requirements and standards',
                'expected_keywords': ['emergency stop', 'e-stop', 'button', 'requirements', 'standard'],
                'difficulty': 'easy'
            },
            {
                'id': 7,
                'question': 'Risk assessment methodology for machinery safety',
                'expected_keywords': ['risk assessment', 'methodology', 'hazard', 'severity', 'probability'],
                'difficulty': 'medium'
            },
            {
                'id': 8,
                'question': 'PFHD calculation for safety-related control systems',
                'expected_keywords': ['PFHD', 'probability', 'failure', 'dangerous', 'calculation'],
                'difficulty': 'hard'
            }
        ]
    
    def evaluate_question(self, question_data: Dict[str, Any], mode: str = 'baseline', k: int = 5) -> Dict[str, Any]:
        """Evaluate a single question with given search mode."""
        question = question_data['question']
        expected_keywords = question_data['expected_keywords']
        
        start_time = time.time()
        
        # Perform search
        contexts = self.search_engine.search(question, k=k, mode=mode)
        
        # Generate answer
        answer_data = self.answer_generator.extract_answer(question, contexts)
        
        search_time = time.time() - start_time
        
        # Calculate relevance score based on keyword presence
        relevance_score = self._calculate_relevance_score(contexts, expected_keywords)
        
        # Check if answer was generated
        has_answer = answer_data['answer'] is not None
        
        return {
            'question_id': question_data['id'],
            'question': question,
            'difficulty': question_data['difficulty'],
            'mode': mode,
            'has_answer': has_answer,
            'answer': answer_data['answer'] if has_answer else answer_data.get('reason', 'No answer'),
            'relevance_score': relevance_score,
            'top_score': contexts[0]['score'] if contexts else 0.0,
            'num_contexts': len(contexts),
            'search_time': round(search_time, 3),
            'contexts': contexts[:3]  # Store top 3 for analysis
        }
    
    def _calculate_relevance_score(self, contexts: List[Dict[str, Any]], expected_keywords: List[str]) -> float:
        """Calculate relevance score based on keyword presence in top contexts."""
        if not contexts:
            return 0.0
        
        # Check top 3 contexts
        top_contexts = contexts[:3]
        total_score = 0.0
        
        for i, context in enumerate(top_contexts):
            text_lower = context['text'].lower()
            keyword_matches = sum(1 for keyword in expected_keywords if keyword.lower() in text_lower)
            
            # Weight by position (first context gets more weight)
            position_weight = 1.0 / (i + 1)
            context_score = (keyword_matches / len(expected_keywords)) * position_weight
            total_score += context_score
        
        # Normalize by number of contexts checked
        return min(total_score / len(top_contexts), 1.0)
    
    def run_evaluation(self) -> Dict[str, Any]:
        """Run full evaluation comparing different search modes."""
        print("Running RAG System Evaluation...")
        print(f"Testing {len(self.test_questions)} questions with 3 search modes")
        
        results = {
            'baseline': [],
            'keyword': [],
            'hybrid': []
        }
        
        modes = ['baseline', 'keyword', 'hybrid']
        
        for question_data in self.test_questions:
            print(f"\nEvaluating Q{question_data['id']}: {question_data['question'][:50]}...")
            
            for mode in modes:
                result = self.evaluate_question(question_data, mode=mode, k=5)
                results[mode].append(result)
                print(f"  {mode:8}: score={result['relevance_score']:.3f}, answer={'✓' if result['has_answer'] else '✗'}")
        
        # Calculate summary statistics
        summary = self._calculate_summary_stats(results)
        
        return {
            'results': results,
            'summary': summary,
            'test_questions': self.test_questions
        }
    
    def _calculate_summary_stats(self, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Calculate summary statistics for each mode."""
        summary = {}
        
        for mode, mode_results in results.items():
            relevance_scores = [r['relevance_score'] for r in mode_results]
            answer_rates = [1 if r['has_answer'] else 0 for r in mode_results]
            search_times = [r['search_time'] for r in mode_results]
            
            summary[mode] = {
                'avg_relevance_score': round(sum(relevance_scores) / len(relevance_scores), 3),
                'answer_rate': round(sum(answer_rates) / len(answer_rates), 3),
                'avg_search_time': round(sum(search_times) / len(search_times), 3),
                'total_questions': len(mode_results)
            }
        
        return summary
    
    def print_results_table(self, evaluation_results: Dict[str, Any]):
        """Print formatted results table."""
        results = evaluation_results['results']
        summary = evaluation_results['summary']
        
        print("\n" + "="*80)
        print("EVALUATION RESULTS")
        print("="*80)
        
        # Question-by-question results
        print(f"\n{'ID':<3} {'Question':<40} {'Baseline':<10} {'Keyword':<10} {'Hybrid':<10}")
        print("-" * 80)
        
        for i in range(len(self.test_questions)):
            q_id = self.test_questions[i]['id']
            question = self.test_questions[i]['question'][:37] + "..." if len(self.test_questions[i]['question']) > 40 else self.test_questions[i]['question']
            
            baseline_score = results['baseline'][i]['relevance_score']
            keyword_score = results['keyword'][i]['relevance_score']
            hybrid_score = results['hybrid'][i]['relevance_score']
            
            print(f"{q_id:<3} {question:<40} {baseline_score:<10.3f} {keyword_score:<10.3f} {hybrid_score:<10.3f}")
        
        # Summary statistics
        print("\n" + "="*50)
        print("SUMMARY STATISTICS")
        print("="*50)
        
        print(f"{'Metric':<25} {'Baseline':<10} {'Keyword':<10} {'Hybrid':<10}")
        print("-" * 50)
        
        for metric in ['avg_relevance_score', 'answer_rate', 'avg_search_time']:
            metric_name = metric.replace('_', ' ').title()
            baseline_val = summary['baseline'][metric]
            keyword_val = summary['keyword'][metric]
            hybrid_val = summary['hybrid'][metric]
            
            print(f"{metric_name:<25} {baseline_val:<10} {keyword_val:<10} {hybrid_val:<10}")
        
        # Improvement analysis
        print("\n" + "="*40)
        print("IMPROVEMENT ANALYSIS")
        print("="*40)
        
        baseline_avg = summary['baseline']['avg_relevance_score']
        hybrid_avg = summary['hybrid']['avg_relevance_score']
        improvement = hybrid_avg - baseline_avg
        
        print(f"Hybrid vs Baseline improvement: {improvement:+.3f}")
        print(f"Relative improvement: {(improvement/baseline_avg)*100:+.1f}%")
        
        # Best performing mode
        best_mode = max(summary.keys(), key=lambda x: summary[x]['avg_relevance_score'])
        print(f"Best performing mode: {best_mode} ({summary[best_mode]['avg_relevance_score']:.3f})")
    
    def save_results(self, evaluation_results: Dict[str, Any], filename: str = "evaluation_results.json"):
        """Save evaluation results to JSON file."""
        with open(filename, 'w') as f:
            json.dump(evaluation_results, f, indent=2)
        print(f"\nResults saved to {filename}")


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    
    # Run evaluation
    results = evaluator.run_evaluation()
    
    # Print results
    evaluator.print_results_table(results)
    
    # Save results
    evaluator.save_results(results)