"""ColPali retriever module for document embedding and retrieval."""

import os
import torch
import logging
from tqdm import tqdm
from colpali_engine.models import ColPali, ColPaliProcessor
from qdrant_client import QdrantClient
from qdrant_client.http import models
import config
from utils import get_device

logger = logging.getLogger(__name__)


class ColPaliRetriever:
    """Handles ColPali model loading, embedding generation, and vector database operations."""
    
    def __init__(self, hf_token: str = None):
        """Initialize the ColPali retriever."""
        self.device = get_device()
        self.hf_token = hf_token or config.HF_TOKEN
        self.model = None
        self.processor = None
        self.qdrant_client = None
        self.collection_name = config.COLLECTION_NAME
        
    def load_model(self):
        """Load ColPali model and processor from HuggingFace."""
        if self.model is not None:
            logger.info("Model already loaded")
            return
        
        logger.info(f"Loading ColPali model: {config.COLPALI_MODEL_NAME}")
        
        try:
            # Login to HuggingFace if token provided
            if self.hf_token:
                from huggingface_hub import login
                login(token=self.hf_token)
            
            # Load model
            self.model = ColPali.from_pretrained(
                pretrained_model_name_or_path=config.COLPALI_MODEL_NAME,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
                cache_dir=config.MODEL_CACHE_DIR
            )
            
            # Load processor
            self.processor = ColPaliProcessor.from_pretrained(
                pretrained_model_name_or_path=config.COLPALI_MODEL_NAME,
                cache_dir=config.MODEL_CACHE_DIR
            )
            
            logger.info("ColPali model and processor loaded successfully")
        except Exception as e:
            logger.error(f"Error loading ColPali model: {e}")
            raise
    
    def init_vector_db(self, recreate=False):
        """Initialize Qdrant vector database."""
        logger.info(f"Connecting to Qdrant at {config.QDRANT_HOST}:{config.QDRANT_PORT}")
        
        try:
            self.qdrant_client = QdrantClient(
                host=config.QDRANT_HOST,
                port=config.QDRANT_PORT
            )
            
            # Check if collection exists
            collections = self.qdrant_client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name in collection_names:
                if recreate:
                    logger.info(f"Deleting existing collection: {self.collection_name}")
                    self.qdrant_client.delete_collection(self.collection_name)
                    self._create_collection()
                else:
                    logger.info(f"Collection {self.collection_name} already exists")
            else:
                self._create_collection()
                
        except Exception as e:
            logger.error(f"Error initializing Qdrant: {e}")
            raise
    
    def _create_collection(self):
        """Create a new Qdrant collection."""
        logger.info(f"Creating collection: {self.collection_name}")
        
        self.qdrant_client.create_collection(
            collection_name=self.collection_name,
            on_disk_payload=True,
            vectors_config=models.VectorParams(
                size=config.VECTOR_SIZE,
                distance=models.Distance.COSINE,
                on_disk=True,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )
        logger.info(f"Collection {self.collection_name} created successfully")
    
    def generate_embeddings(self, dataset, batch_size=config.BATCH_SIZE):
        """
        Generate embeddings for images and store in Qdrant.
        
        Args:
            dataset: List of dictionaries with 'image', 'doc_id', 'page_num'
            batch_size: Number of images to process in each batch
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        logger.info(f"Generating embeddings for {len(dataset)} images")
        
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        with tqdm(total=len(dataset), desc="Indexing Progress") as pbar:
            for i in range(0, len(dataset), batch_size):
                batch = dataset[i:i + batch_size]
                
                try:
                    # Extract images
                    images = [item["image"] for item in batch]
                    
                    # Process and encode images
                    with torch.no_grad():
                        batch_images = self.processor.process_images(images).to(self.model.device)
                        image_embeddings = self.model(**batch_images)
                    
                    # Prepare points for Qdrant
                    points = []
                    for j, embedding in enumerate(image_embeddings):
                        points.append(
                            models.PointStruct(
                                id=i + j,
                                vector=embedding.tolist(),
                                payload={
                                    "doc_id": batch[j]["doc_id"],
                                    "page_num": batch[j]["page_num"],
                                    "pdf_name": batch[j].get("pdf_name", "unknown"),
                                    "source": "pdf_archive",
                                },
                            )
                        )
                    
                    # Upload points to Qdrant
                    self.qdrant_client.upsert(
                        collection_name=self.collection_name,
                        points=points
                    )
                    
                except Exception as e:
                    logger.error(f"Error processing batch {i}: {e}")
                    continue
                
                pbar.update(batch_size)
        
        logger.info("Indexing complete!")
    
    def retrieve(self, query: str, top_k: int = 5):
        """
        Retrieve the most relevant document pages for a query.
        
        Args:
            query: Text query
            top_k: Number of top results to return
        
        Returns:
            List of scored points from Qdrant
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        logger.info(f"Retrieving documents for query: {query}")
        
        with torch.no_grad():
            text_embedding = self.processor.process_queries([query]).to(self.model.device)
            text_embedding = self.model(**text_embedding)
        
        token_query = text_embedding[0].cpu().float().numpy().tolist()
        
        # Query the vector database
        query_result = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=token_query,
            limit=top_k,
            search_params=models.SearchParams(
                quantization=models.QuantizationSearchParams(
                    ignore=True,
                    rescore=True,
                    oversampling=2.0
                )
            )
        )
        
        logger.info(f"Found {len(query_result.points)} relevant documents")
        return query_result.points
    
    def get_stats(self):
        """Get vector database statistics."""
        try:
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "vector_count": collection_info.points_count,
                "vector_size": config.VECTOR_SIZE
            }
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return None
