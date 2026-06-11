#!/bin/bash

# setup.sh - Setup script for Document Agent
# This script sets up the project environment and dependencies

set -e  # Exit on error

echo "🚀 Document Agent Setup Script"
echo "======================================"
echo ""

# Check Python version
echo "✓ Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "  Python version: $python_version"
echo ""

# Create virtual environment
echo "✓ Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "  Virtual environment created"
else
    echo "  Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "✓ Activating virtual environment..."
source venv/bin/activate
echo "  Virtual environment activated"
echo ""

# Upgrade pip
echo "✓ Upgrading pip..."
pip install --upgrade pip setuptools wheel > /dev/null 2>&1
echo "  pip upgraded"
echo ""

# Install dependencies
echo "✓ Installing Python dependencies..."
pip install -r requirements.txt > /dev/null 2>&1
echo "  Dependencies installed"
echo ""

# Setup environment file
echo "✓ Setting up environment configuration..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "  .env file created from template"
    echo "  ⚠️  Please edit .env and add your credentials:"
    echo "      - HUGGING_FACE_TOKEN: Get from https://huggingface.co/settings/tokens"
    echo "      - AWS credentials: If using Amazon Nova from Bedrock"
else
    echo "  .env file already exists"
fi
echo ""

# Create directories
echo "✓ Creating project directories..."
mkdir -p pdf_data
mkdir -p matched_images
mkdir -p model_cache
mkdir -p qdrant_storage
echo "  Directories created"
echo ""

# Check Qdrant
echo "✓ Checking Docker and Qdrant..."
if command -v docker &> /dev/null; then
    echo "  Docker is installed"
    echo ""
    echo "  To start Qdrant:"
    echo "  docker run -p 6333:6333 -p 6334:6334 \\"
    echo "      -v \$(pwd)/qdrant_storage:/qdrant/storage:z \\"
    echo "      qdrant/qdrant"
else
    echo "  ⚠️  Docker not found. Please install Docker to run Qdrant."
fi
echo ""

# Summary
echo "======================================"
echo "✅ Setup Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Edit .env and add your API keys"
echo "2. Start Qdrant: docker run -p 6333:6333 -p 6334:6334 \\"
echo "                   -v \$(pwd)/qdrant_storage:/qdrant/storage:z qdrant/qdrant"
echo "3. Add PDF files to pdf_data/ directory"
echo "4. Activate venv: source venv/bin/activate"
echo "5. Index documents: python main.py --index"
echo "6. Query documents: python main.py --query 'Your question'"
echo ""
