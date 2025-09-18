#!/usr/bin/env python3
"""
Setup script for Mini RAG + Reranker system.
Handles installation and initial setup.
"""

import os
import sys
import subprocess
import zipfile
import json


def install_requirements():
    """Install Python requirements."""
    print("Installing Python requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        return False


def setup_data_directory():
    """Create data directory for PDFs."""
    data_dir = "data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"✓ Created {data_dir} directory")
    else:
        print(f"✓ {data_dir} directory already exists")
    
    return data_dir


def extract_pdfs_if_present():
    """Extract PDFs from zip file if present."""
    zip_files = [f for f in os.listdir('.') if f.endswith('.zip') and 'industrial' in f.lower()]
    
    if not zip_files:
        print("⚠ No industrial safety PDF zip file found")
        print("  Please place the industrial-safety-pdfs.zip file in this directory")
        return False
    
    zip_file = zip_files[0]
    data_dir = "data"
    
    try:
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            # Extract only PDF files
            pdf_files = [f for f in zip_ref.namelist() if f.lower().endswith('.pdf')]
            
            for pdf_file in pdf_files:
                # Extract to data directory with just the filename
                filename = os.path.basename(pdf_file)
                if filename:  # Skip directories
                    with zip_ref.open(pdf_file) as source, open(os.path.join(data_dir, filename), 'wb') as target:
                        target.write(source.read())
            
            print(f"✓ Extracted {len(pdf_files)} PDF files to {data_dir}/")
            return True
    
    except Exception as e:
        print(f"✗ Error extracting PDFs: {e}")
        return False


def check_database():
    """Check if database exists."""
    if os.path.exists("rag_db.sqlite"):
        print("✓ Database already exists")
        return True
    else:
        print("⚠ Database not found - will be created during ingestion")
        return False


def run_ingestion():
    """Run the document ingestion process."""
    if not os.path.exists("data") or not os.listdir("data"):
        print("⚠ No PDF files found in data/ directory")
        print("  Please add PDF files to data/ directory before running ingestion")
        return False
    
    print("Running document ingestion...")
    try:
        subprocess.check_call([sys.executable, "ingest.py"])
        print("✓ Document ingestion completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error during ingestion: {e}")
        return False


def main():
    """Main setup process."""
    print("Mini RAG + Reranker System Setup")
    print("=" * 40)
    
    # Step 1: Install requirements
    if not install_requirements():
        print("Setup failed at requirements installation")
        return
    
    # Step 2: Setup data directory
    setup_data_directory()
    
    # Step 3: Extract PDFs if zip file is present
    extract_pdfs_if_present()
    
    # Step 4: Check database
    check_database()
    
    # Step 5: Ask user if they want to run ingestion
    if os.path.exists("data") and os.listdir("data"):
        response = input("\nRun document ingestion now? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            if run_ingestion():
                print("\n✓ Setup completed successfully!")
                print("\nNext steps:")
                print("1. Run 'python app.py' to start the API server")
                print("2. Run 'python evaluate.py' to test the system")
            else:
                print("\n⚠ Setup completed with warnings")
        else:
            print("\n⚠ Setup completed - run 'python ingest.py' when ready")
    else:
        print("\n⚠ Setup completed - add PDF files to data/ directory and run 'python ingest.py'")


if __name__ == "__main__":
    main()