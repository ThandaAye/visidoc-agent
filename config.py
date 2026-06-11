"""Configuration settings for the document agent."""

import os
from dotenv import load_dotenv

load_dotenv()

# Paths
PDF_DIR = "pdf_data"
MATCHED_IMAGES_DIR = "matched_images"
MODEL_CACHE_DIR = "./model_cache"

# Qdrant Configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "document_collection")
VECTOR_SIZE = 128

# ColPali Configuration
COLPALI_MODEL_NAME = "vidore/colpali-v1.3"
TOKENIZERS_PARALLELISM = False

# Batch processing
BATCH_SIZE = 4

# Amazon Nova Configuration
NOVA_MODEL_ID = "us.amazon.nova-pro-v1:0"
NOVA_REGION = os.getenv("AWS_REGION", "us-east-1")

# HuggingFace Token
HF_TOKEN = os.getenv("HUGGING_FACE_TOKEN")

# PDF Processing
POPPLER_PATH = os.getenv("POPPLER_PATH", "/opt/homebrew/bin")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
