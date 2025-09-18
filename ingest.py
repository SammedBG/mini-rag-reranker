#!/usr/bin/env python3
"""
Document ingestion pipeline for RAG system.
Extracts text from PDFs, chunks it, and stores in SQLite with embeddings.
"""

import os
import json
import sqlite3
import hashlib
from typing import List, Dict, Any
import PyPDF2
try:
    from sentence_transformers import SentenceTransformer
    USE_SENTENCE_TRANSFORMERS = True
except ImportError:
    print("Warning: sentence-transformers not available. Use ingest_simple.py instead.")
    USE_SENTENCE_TRANSFORMERS = False
    SentenceTransformer = None
import numpy as np


class DocumentProcessor:
    def __init__(self, db_path: str = "rag_db.sqlite"):
        self.db_path = db_path
        if not USE_SENTENCE_TRANSFORMERS:
            raise ImportError("sentence-transformers not available. Please use ingest_simple.py instead.")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.setup_database()
    
    def setup_database(self):
        """Initialize SQLite database with required tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Main chunks table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE,
                source_file TEXT,
                page_num INTEGER,
                text TEXT,
                embedding BLOB,
                word_count INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # FTS table for keyword search
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id,
                text,
                source_file
            )
        """)
        
        conn.commit()
        conn.close()
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract text from PDF, returning list of pages with metadata."""
        pages = []
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    text = page.extract_text()
                    if text.strip():  # Only include pages with text
                        pages.append({
                            'page_num': page_num,
                            'text': text.strip(),
                            'source_file': os.path.basename(pdf_path)
                        })
        except Exception as e:
            print(f"Error processing {pdf_path}: {e}")
        
        return pages
    
    def chunk_text(self, text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks of roughly chunk_size words."""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            if len(chunk_words) >= 20:  # Minimum chunk size
                chunks.append(' '.join(chunk_words))
        
        return chunks
    
    def generate_chunk_id(self, text: str, source_file: str, page_num: int) -> str:
        """Generate unique ID for chunk based on content and metadata."""
        content = f"{source_file}:{page_num}:{text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def store_chunks(self, chunks_data: List[Dict[str, Any]]):
        """Store chunks in database with embeddings."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Generate embeddings in batches
        texts = [chunk['text'] for chunk in chunks_data]
        print(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Store chunks
        for chunk_data, embedding in zip(chunks_data, embeddings):
            chunk_id = chunk_data['chunk_id']
            
            # Store in main table
            cursor.execute("""
                INSERT OR REPLACE INTO chunks 
                (chunk_id, source_file, page_num, text, embedding, word_count)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                chunk_id,
                chunk_data['source_file'],
                chunk_data['page_num'],
                chunk_data['text'],
                embedding.tobytes(),
                len(chunk_data['text'].split())
            ))
            
            # Store in FTS table
            cursor.execute("""
                INSERT OR REPLACE INTO chunks_fts (chunk_id, text, source_file)
                VALUES (?, ?, ?)
            """, (chunk_id, chunk_data['text'], chunk_data['source_file']))
        
        conn.commit()
        conn.close()
        print(f"Stored {len(chunks_data)} chunks in database")
    
    def process_documents(self, data_dir: str = "data"):
        """Process all PDFs in the data directory."""
        if not os.path.exists(data_dir):
            print(f"Data directory {data_dir} not found. Please extract PDFs there.")
            return
        
        all_chunks = []
        
        # Look for PDFs in data_dir and subdirectories
        pdf_files = []
        for root, dirs, files in os.walk(data_dir):
            for filename in files:
                if filename.lower().endswith('.pdf'):
                    pdf_path = os.path.join(root, filename)
                    pdf_files.append(pdf_path)
        
        if not pdf_files:
            print(f"No PDF files found in {data_dir} or its subdirectories.")
            return
        
        print(f"Found {len(pdf_files)} PDF files to process")
        
        for pdf_path in pdf_files:
            filename = os.path.basename(pdf_path)
            print(f"Processing {filename}...")
            
            pages = self.extract_text_from_pdf(pdf_path)
            
            for page_data in pages:
                chunks = self.chunk_text(page_data['text'])
                
                for chunk_text in chunks:
                    chunk_id = self.generate_chunk_id(
                        chunk_text, 
                        page_data['source_file'], 
                        page_data['page_num']
                    )
                    
                    all_chunks.append({
                        'chunk_id': chunk_id,
                        'source_file': page_data['source_file'],
                        'page_num': page_data['page_num'],
                        'text': chunk_text
                        })
        
        if all_chunks:
            self.store_chunks(all_chunks)
            print(f"Successfully processed {len(all_chunks)} chunks from {len(set(c['source_file'] for c in all_chunks))} documents")
        else:
            print("No chunks to process. Check your PDF files.")


if __name__ == "__main__":
    processor = DocumentProcessor()
    processor.process_documents()