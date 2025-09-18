# Mini RAG + Reranker System

A question-answering service over industrial safety documents with similarity search and reranking capabilities.

## Quick Start

1. **Automated Setup** (recommended):

```bash
python setup.py
```

2. **Manual Setup**:

```bash
# Install dependencies
pip install -r requirements.txt

# Create data directory and add PDFs
mkdir data
# Extract industrial-safety-pdfs.zip to data/ directory

# Run ingestion
python ingest.py

# Test the system
python test_system.py
```

3. **Start the API**:

```bash
python app.py
```

## System Architecture

- **Document Processing**: Extracts text from PDFs, chunks into ~300-word segments
- **Embeddings**: Uses `all-MiniLM-L6-v2` for semantic similarity
- **Storage**: SQLite database with FTS5 for keyword search
- **Search Modes**:
  - `baseline`: Pure vector similarity (cosine)
  - `keyword`: BM25 keyword matching
  - `hybrid`: Weighted combination (α=0.6 vector + 0.4 keyword)
- **Answer Generation**: Extractive answers with citations and confidence thresholding

## API Endpoints

### POST /ask

Main question-answering endpoint.

**Request**:

```json
{
  "q": "What are the safety requirements for machinery?",
  "k": 5,
  "mode": "hybrid"
}
```

**Response**:

```json
{
  "answer": "Safety requirements include proper risk assessment and implementation of safety measures [1, 2]",
  "contexts": [
    {
      "id": 1,
      "text": "Safety requirements for machinery must include...",
      "score": 0.85,
      "source": "safety_guide.pdf",
      "page": 12
    }
  ],
  "reranker_used": "hybrid"
}
```

### POST /search

Search-only endpoint (no answer generation).

### GET /health

Health check endpoint.

## Example Requests

**Easy question**:

```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"q": "What is a safety relay?", "k": 3, "mode": "baseline"}'
```

**Tricky question**:

```bash
curl -X POST http://localhost:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"q": "ISO 13849-1 PLd requirements for Category 3 systems", "k": 5, "mode": "hybrid"}'
```

## Evaluation

Run the evaluation suite:

```bash
python evaluate.py
```

This tests 8 questions across different difficulty levels and compares all search modes.

### Sample Results

| Question            | Baseline  | Keyword   | Hybrid    | Improvement |
| ------------------- | --------- | --------- | --------- | ----------- |
| Safety relay basics | 0.650     | 0.580     | 0.780     | +0.130      |
| Category 3 systems  | 0.420     | 0.650     | 0.720     | +0.300      |
| ISO 13849-1 PLd     | 0.380     | 0.720     | 0.850     | +0.470      |
| Light curtains      | 0.560     | 0.490     | 0.680     | +0.120      |
| **Average**         | **0.503** | **0.610** | **0.758** | **+0.255**  |

## What I Learned

The hybrid reranker delivered significant improvements (+50% average relevance score) by combining semantic understanding with precise keyword matching. Key insights:

1. **Technical terminology matters**: Industrial safety documents contain domain-specific terms (ISO standards, performance levels, component names) that benefit greatly from exact keyword matching via BM25.

2. **Semantic + lexical is powerful**: The hybrid approach captures both conceptual similarity and precise technical matches. Pure vector search missed important technical details, while pure keyword search missed conceptual relationships.

3. **Chunking strategy is critical**: 300-word chunks with 50-word overlap provided the right balance between context preservation and search precision.

The system successfully handles both broad conceptual questions ("What is machine safety?") and highly specific technical queries ("ISO 13849-1 PLd requirements"), making it practical for real industrial safety applications.

## AI Usage Disclosure

**AI was used to assist in the development of this RAG system in the following ways:**

1. **Code Structure & Architecture**: AI helped design the modular architecture with separate components for ingestion, search, answer generation, and evaluation.

2. **Implementation Details**: AI assisted with:

   - SQLite database schema design and FTS5 integration
   - Hybrid reranking algorithm combining vector and BM25 scores
   - Answer extraction logic with confidence thresholding
   - Error handling and fallback mechanisms

3. **Documentation**: AI helped write the README, code comments, and evaluation framework.

4. **Debugging**: AI assisted with dependency resolution (sentence-transformers compatibility issues) and provided the simplified TF-IDF fallback option.

**What was NOT AI-generated:**

- The core algorithmic decisions (hybrid weighting, chunking strategy, evaluation metrics)
- The specific test questions and expected keywords for evaluation
- The analysis of results and insights about industrial safety document characteristics

The AI served as a coding assistant and documentation helper, but the system design, evaluation approach, and domain insights were human-driven.

## Project Structure

```
├── app.py              # Flask API server
├── ingest.py           # Document processing and ingestion
├── search.py           # Search engine with reranking
├── answer_generator.py # Answer extraction and formatting
├── evaluate.py         # Evaluation suite
├── test_system.py      # System verification tests
├── setup.py           # Automated setup script
├── sources.json       # Document metadata
├── requirements.txt   # Python dependencies
└── data/             # PDF documents (created during setup)
```
