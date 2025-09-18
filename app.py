#!/usr/bin/env python3
"""
Flask API for Mini RAG + Reranker system.
Provides /ask endpoint for question answering.
"""

from flask import Flask, request, jsonify
import os
from search import SearchEngine
from answer_generator import AnswerGenerator

app = Flask(__name__)

# Initialize components
search_engine = None
answer_generator = AnswerGenerator()

def initialize_components():
    """Initialize search engine and other components."""
    global search_engine
    
    if not os.path.exists("rag_db.sqlite"):
        return False, "Database not found. Please run ingest.py first."
    
    try:
        search_engine = SearchEngine()
        return True, "Components initialized successfully"
    except Exception as e:
        return False, f"Error initializing components: {str(e)}"

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    if search_engine is None:
        success, message = initialize_components()
        if not success:
            return jsonify({'status': 'error', 'message': message}), 500
    
    return jsonify({'status': 'healthy', 'message': 'RAG system is running'})

@app.route('/ask', methods=['POST'])
def ask_question():
    """
    Main question answering endpoint.
    
    Expected JSON payload:
    {
        "q": "question text",
        "k": 5,  # optional, default 5
        "mode": "baseline|keyword|hybrid"  # optional, default "baseline"
    }
    """
    try:
        # Initialize components if needed
        if search_engine is None:
            success, message = initialize_components()
            if not success:
                return jsonify({'error': message}), 500
        
        # Parse request
        data = request.get_json()
        if not data or 'q' not in data:
            return jsonify({'error': 'Missing required field: q (question)'}), 400
        
        query = data['q'].strip()
        if not query:
            return jsonify({'error': 'Question cannot be empty'}), 400
        
        k = data.get('k', 5)
        mode = data.get('mode', 'baseline')
        
        # Validate parameters
        if not isinstance(k, int) or k < 1 or k > 20:
            return jsonify({'error': 'k must be an integer between 1 and 20'}), 400
        
        if mode not in ['baseline', 'keyword', 'hybrid']:
            return jsonify({'error': 'mode must be one of: baseline, keyword, hybrid'}), 400
        
        # Perform search
        contexts = search_engine.search(query, k=k, mode=mode)
        
        # Generate answer
        answer_data = answer_generator.extract_answer(query, contexts)
        response = answer_generator.format_response(query, answer_data, mode)
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/search', methods=['POST'])
def search_only():
    """
    Search-only endpoint that returns contexts without answer generation.
    Useful for debugging and evaluation.
    """
    try:
        if search_engine is None:
            success, message = initialize_components()
            if not success:
                return jsonify({'error': message}), 500
        
        data = request.get_json()
        if not data or 'q' not in data:
            return jsonify({'error': 'Missing required field: q (question)'}), 400
        
        query = data['q'].strip()
        k = data.get('k', 5)
        mode = data.get('mode', 'baseline')
        
        contexts = search_engine.search(query, k=k, mode=mode)
        
        # Format contexts
        formatted_contexts = []
        for i, context in enumerate(contexts, 1):
            formatted_contexts.append({
                'id': i,
                'text': context['text'][:300] + '...' if len(context['text']) > 300 else context['text'],
                'score': round(context['score'], 3),
                'source': context['source_file'],
                'page': context['page_num'],
                'chunk_id': context['chunk_id']
            })
        
        return jsonify({
            'query': query,
            'mode': mode,
            'contexts': formatted_contexts
        })
    
    except Exception as e:
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({'error': 'Method not allowed'}), 405

if __name__ == '__main__':
    print("Starting Mini RAG + Reranker API...")
    
    # Check if database exists
    if not os.path.exists("rag_db.sqlite"):
        print("Warning: Database not found. Please run 'python ingest.py' first.")
    
    # Initialize components
    success, message = initialize_components()
    if success:
        print(f"✓ {message}")
    else:
        print(f"⚠ {message}")
    
    print("\nAPI Endpoints:")
    print("  POST /ask     - Ask a question")
    print("  POST /search  - Search only (no answer generation)")
    print("  GET  /health  - Health check")
    print("\nExample request:")
    print('curl -X POST http://localhost:5000/ask -H "Content-Type: application/json" -d \'{"q": "What is a safety relay?", "k": 3, "mode": "hybrid"}\'')
    
    app.run(debug=True, host='0.0.0.0', port=5000)