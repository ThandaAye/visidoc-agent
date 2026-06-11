#!/usr/bin/env python3
"""
Main script for the Document Agent.

This script implements an intelligent document processing system using:
- ColPali: Vision-based document retrieval
- Amazon Nova: Multimodal language model
- CrewAI: Agent orchestration framework
"""

import os
import sys
import logging
import argparse
from pathlib import Path

# Configure logging
import utils
utils.setup_logging()
logger = logging.getLogger(__name__)

from colpali_retriever import ColPaliRetriever
from agent_crew import DocumentAgentCrew
import config


def init_system():
    """Initialize the document agent system."""
    logger.info("=" * 60)
    logger.info("Initializing Document Agent System")
    logger.info("=" * 60)
    
    # Setup directories
    utils.setup_directories()
    
    # Validate setup
    if not utils.validate_setup():
        logger.warning("Some configuration warnings were found, but continuing...")
    
    # Initialize retriever
    logger.info("\nInitializing ColPali Retriever...")
    retriever = ColPaliRetriever(hf_token=config.HF_TOKEN)
    retriever.load_model()
    retriever.init_vector_db(recreate=False)
    
    return retriever


def index_documents(retriever):
    """Index documents in the vector database."""
    logger.info("=" * 60)
    logger.info("Indexing Documents")
    logger.info("=" * 60)
    
    # Check if PDFs exist
    pdf_files = [f for f in os.listdir(config.PDF_DIR) if f.endswith(".pdf")]
    
    if not pdf_files:
        logger.error(f"No PDF files found in {config.PDF_DIR}")
        logger.info("Please place PDF files in the pdf_data directory and try again.")
        return None
    
    logger.info(f"Found {len(pdf_files)} PDF files")
    
    # Convert PDFs to images
    logger.info("\nConverting PDFs to images...")
    dataset = utils.convert_pdfs_to_images(config.PDF_DIR)
    
    if not dataset:
        logger.error("Failed to convert PDFs to images")
        return None
    
    logger.info(f"Created {len(dataset)} images from PDFs")
    
    # Generate embeddings
    logger.info("\nGenerating embeddings and storing in Qdrant...")
    retriever.generate_embeddings(dataset)
    
    # Show statistics
    stats = retriever.get_stats()
    if stats:
        logger.info(f"\nVector Database Statistics:")
        logger.info(f"  Collection: {stats['collection_name']}")
        logger.info(f"  Vectors: {stats['vector_count']}")
        logger.info(f"  Vector Size: {stats['vector_size']}")
    
    return dataset


def setup_agent_crew(retriever, dataset):
    """Setup the CrewAI agent crew."""
    logger.info("=" * 60)
    logger.info("Setting Up Agent Crew")
    logger.info("=" * 60)
    
    logger.info("\nBuilding CrewAI crew...")
    crew = DocumentAgentCrew(retriever, dataset)
    crew.build_crew()
    
    logger.info("Agent crew built successfully")
    return crew


def query_documents(crew, query_text):
    """Query the document agent."""
    logger.info("=" * 60)
    logger.info(f"Processing Query: {query_text}")
    logger.info("=" * 60)
    
    result = crew.query(query_text)
    
    logger.info("\n" + "=" * 60)
    logger.info("Query Result")
    logger.info("=" * 60)
    print("\n" + str(result))
    
    return result


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Intelligent Document Agent with Vision-Language Models"
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Index documents from pdf_data directory"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Query the document agent"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive query mode"
    )
    
    args = parser.parse_args()
    
    # Initialize system
    retriever = init_system()
    
    # Index documents if requested
    dataset = None
    if args.index:
        dataset = index_documents(retriever)
        if dataset is None:
            return 1
    else:
        # Check if we have indexed documents
        stats = retriever.get_stats()
        if stats and stats['vector_count'] > 0:
            logger.info(f"Using existing index with {stats['vector_count']} vectors")
            # Load dataset from existing PDFs (needed for agent crew)
            dataset = utils.convert_pdfs_to_images(config.PDF_DIR)
        else:
            logger.warning("No indexed documents found. Please run with --index first.")
            logger.info("Example: python main.py --index --query 'Your question here'")
            return 1
    
    # Setup agent crew
    crew = setup_agent_crew(retriever, dataset)
    
    # Handle queries
    if args.query:
        query_documents(crew, args.query)
    elif args.interactive:
        logger.info("\n" + "=" * 60)
        logger.info("Interactive Mode")
        logger.info("=" * 60)
        logger.info("Enter your queries (type 'exit' to quit)\n")
        
        while True:
            try:
                query = input("Query: ").strip()
                if query.lower() == "exit":
                    logger.info("Exiting interactive mode")
                    break
                if query:
                    query_documents(crew, query)
                    print()
            except KeyboardInterrupt:
                logger.info("\nInterrupted by user")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
    else:
        logger.info("\nNo query provided. Use --query or --interactive for queries.")
        logger.info("Example: python main.py --query 'Your question here'")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
