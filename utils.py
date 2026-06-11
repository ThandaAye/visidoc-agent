"""Utility functions for the document agent."""

import os
import shutil
import torch
import logging
from pathlib import Path
from pdf2image import convert_from_path
from PIL import Image
from tqdm import tqdm
import config

logger = logging.getLogger(__name__)


def setup_directories():
    """Create necessary directories for the project."""
    dirs = [config.PDF_DIR, config.MATCHED_IMAGES_DIR, config.MODEL_CACHE_DIR]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        logger.info(f"Directory ready: {dir_path}")


def get_device():
    """Determine the best available device for computation."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    
    logger.info(f"Using device: {device}")
    return device


def convert_pdfs_to_images(pdf_folder, poppler_path=config.POPPLER_PATH):
    """
    Convert PDFs into a dictionary of PIL images.
    
    Args:
        pdf_folder: Path to folder containing PDF files
        poppler_path: Path to poppler installation (required for pdf2image)
    
    Returns:
        List of dictionaries containing image data with doc_id and page_num
    """
    pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]
    all_images = []
    
    logger.info(f"Found {len(pdf_files)} PDF files")
    
    for doc_id, pdf_file in enumerate(pdf_files):
        pdf_path = os.path.join(pdf_folder, pdf_file)
        logger.info(f"Converting PDF: {pdf_file}")
        
        try:
            images = convert_from_path(pdf_path, poppler_path=poppler_path)
            
            for page_num, image in enumerate(images):
                all_images.append({
                    "doc_id": doc_id,
                    "page_num": page_num,
                    "image": image.convert("RGB"),
                    "pdf_name": pdf_file
                })
            
            logger.info(f"Converted {len(images)} pages from {pdf_file}")
        except Exception as e:
            logger.error(f"Error converting {pdf_file}: {e}")
            continue
    
    logger.info(f"Total images created: {len(all_images)}")
    return all_images


def clear_directory(directory_path):
    """Clear all files from a directory."""
    if os.path.exists(directory_path):
        shutil.rmtree(directory_path)
    os.makedirs(directory_path, exist_ok=True)
    logger.info(f"Cleared directory: {directory_path}")


def setup_logging(log_level=config.LOG_LEVEL):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def validate_setup():
    """Validate that all required configurations are set."""
    errors = []
    
    if not config.HF_TOKEN:
        errors.append("HUGGING_FACE_TOKEN is not set")
    
    if not os.path.exists(config.PDF_DIR):
        logger.warning(f"PDF directory {config.PDF_DIR} not found. Creating it.")
        Path(config.PDF_DIR).mkdir(parents=True, exist_ok=True)
    
    if errors:
        logger.warning("Configuration warnings:")
        for error in errors:
            logger.warning(f"  - {error}")
    
    return len(errors) == 0
