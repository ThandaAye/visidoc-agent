"""CrewAI agents for document retrieval and answering."""

import os
import shutil
import torch
import logging
from pathlib import Path
from crewai import Agent, Task, Crew, LLM, Process
from crewai_tools import tool
from colpali_retriever import ColPaliRetriever
import config

logger = logging.getLogger(__name__)


class DocumentAgentCrew:
    """Manages CrewAI agents for document retrieval and answering."""
    
    def __init__(self, retriever: ColPaliRetriever, dataset):
        """
        Initialize the agent crew.
        
        Args:
            retriever: ColPaliRetriever instance
            dataset: List of image dictionaries with doc_id, page_num, image
        """
        self.retriever = retriever
        self.dataset = dataset
        self.llm = LLM(model=config.NOVA_MODEL_ID, region=config.NOVA_REGION)
        self.crew = None
        self.retrieval_agent = None
        self.answering_agent = None
    
    def _create_retrieval_tool(self):
        """Create the retrieval tool for the knowledge retriever agent."""
        retriever = self.retriever
        dataset = self.dataset
        
        @tool
        def retrieve_from_qdrant(query: str):
            """
            Retrieve the most relevant documents from Qdrant vector database
            based on the given text query.
            
            Args:
                query (str): The user query to search in the knowledge base.
            
            Returns:
                list: List of paths to the matched images.
            """
            logger.info(f"Retrieving documents for query: {query}")
            
            # Get query results from Qdrant
            query_results = retriever.retrieve(query, top_k=5)
            
            matched_images_path = []
            
            # Clear and recreate matched images directory
            if os.path.exists(config.MATCHED_IMAGES_DIR):
                shutil.rmtree(config.MATCHED_IMAGES_DIR)
            os.makedirs(config.MATCHED_IMAGES_DIR)
            
            # Save matched images
            for result in query_results:
                doc_id = result.payload["doc_id"]
                page_num = result.payload["page_num"]
                score = result.score
                
                logger.info(f"Found: doc_id={doc_id}, page={page_num}, score={score:.2f}")
                
                # Find matching image in dataset
                for item in dataset:
                    if item["doc_id"] == doc_id and item["page_num"] == page_num:
                        image_filename = os.path.join(
                            config.MATCHED_IMAGES_DIR,
                            f"match_doc_{doc_id}_page_{page_num}.png"
                        )
                        item["image"].save(image_filename, "PNG")
                        matched_images_path.append(image_filename)
                        logger.info(f"Saved: {image_filename}")
                        break
            
            logger.info(f"Retrieved {len(matched_images_path)} relevant images")
            return matched_images_path
        
        return retrieve_from_qdrant
    
    def build_crew(self):
        """Build the CrewAI crew with retrieval and answering agents."""
        
        # Create the retrieval tool
        retrieve_tool = self._create_retrieval_tool()
        
        # Define the Knowledge Retriever Agent
        self.retrieval_agent = Agent(
            role="Knowledge Retriever",
            goal="Retrieve the most relevant document pages from the knowledge base based on the user's question.",
            backstory="An intelligent document assistant specialized in identifying the most relevant content based on user queries. Expert in understanding document layouts and visual content.",
            tools=[retrieve_tool],
            allow_delegation=False,
            verbose=True,
            llm=self.llm
        )
        
        # Define the Multimodal Knowledge Expert Agent
        self.answering_agent = Agent(
            role="Multimodal Knowledge Expert",
            goal="Accurately interpret the provided images and extract relevant information to answer the question.",
            backstory="An advanced AI specialized in multimodal reasoning, capable of analyzing both text and images to provide the most precise and insightful answers. Expert in interpreting diagrams, charts, equations, and text simultaneously.",
            multimodal=True,
            allow_delegation=False,
            verbose=True,
            llm=self.llm
        )
        
        # Define tasks
        retrieval_task = Task(
            description="Retrieve the most relevant images from the knowledge base based on the given query.",
            agent=self.retrieval_agent,
            expected_output="A list of image file paths related to the query."
        )
        
        answering_task = Task(
            description="Using the retrieved images, generate a precise answer to the query: {query_text}. Analyze all visual and textual elements in the images.",
            agent=self.answering_agent,
            expected_output="A clear and well-structured explanation based on the extracted information from the images."
        )
        
        # Assemble the Crew
        self.crew = Crew(
            agents=[self.retrieval_agent, self.answering_agent],
            tasks=[retrieval_task, answering_task],
            process=Process.sequential,
            verbose=True
        )
        
        logger.info("CrewAI crew built successfully")
    
    def query(self, query_text: str):
        """
        Run the crew to answer a query.
        
        Args:
            query_text: The user's question
        
        Returns:
            The crew's response
        """
        if self.crew is None:
            raise ValueError("Crew not built. Call build_crew() first.")
        
        logger.info(f"Processing query: {query_text}")
        
        try:
            result = self.crew.kickoff(inputs={"query_text": query_text})
            logger.info("Query processing complete")
            return result
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise
