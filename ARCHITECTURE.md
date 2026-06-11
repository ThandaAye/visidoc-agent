# System Architecture

## Overview

The Document Agent is a multimodal RAG system that combines three key components:

1. **ColPali** - Vision-based document retrieval
2. **Amazon Nova** - Multimodal language model for generation
3. **CrewAI** - Agent orchestration framework

```
┌─────────────────────────────────────────────────────────────────┐
│                    Document Agent System                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  PDF Input   │  │   ColPali    │  │    Qdrant    │          │
│  │   Files      │──▶ Processor    │──▶ Vector DB   │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│                                              │                  │
│  ┌──────────────┐  ┌──────────────┐        │                  │
│  │    User      │  │ Retriever    │        │                  │
│  │    Query     │──▶   Agent      │◀───────┘                  │
│  └──────────────┘  └──────────────┘                           │
│                            │                                   │
│                            ▼                                   │
│                  ┌──────────────────┐                          │
│                  │   Answering      │                          │
│                  │   Agent (Nova)   │                          │
│                  └──────────────────┘                          │
│                            │                                   │
│                            ▼                                   │
│                  ┌──────────────────┐                          │
│                  │   Final Answer   │                          │
│                  └──────────────────┘                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Component Architecture

### 1. ColPali Retriever (`colpali_retriever.py`)

**Purpose**: Handles document embedding and retrieval using ColPali model

**Key Classes**:
- `ColPaliRetriever`: Main class for document retrieval

**Key Methods**:
- `load_model()`: Load ColPali model and processor from HuggingFace
- `init_vector_db()`: Initialize Qdrant vector database
- `generate_embeddings()`: Convert document pages to embeddings
- `retrieve()`: Query vector database for relevant pages
- `get_stats()`: Get database statistics

**Flow**:
```
PDF Files
    ↓
convert_pdfs_to_images()
    ↓
PIL Images
    ↓
ColPali Processor
    ↓
Image Patches
    ↓
Vision Encoder
    ↓
Embeddings
    ↓
Qdrant Vector DB
```

### 2. Agent Crew (`agent_crew.py`)

**Purpose**: Orchestrate retrieval and answering agents using CrewAI

**Key Classes**:
- `DocumentAgentCrew`: Manages agent crew setup and execution

**Key Methods**:
- `build_crew()`: Build retrieval and answering agents
- `query()`: Execute crew with user query

**Agents**:

#### Retrieval Agent
- **Role**: Knowledge Retriever
- **Goal**: Retrieve most relevant document pages
- **Tools**: `retrieve_from_qdrant` tool

#### Answering Agent
- **Role**: Multimodal Knowledge Expert
- **Goal**: Analyze images and generate answers
- **Capabilities**: Multimodal reasoning

**Flow**:
```
User Query
    ↓
Retrieval Agent
    ↓
retrieve_from_qdrant() Tool
    ↓
Query Vector DB
    ↓
Top-K Pages (as images)
    ↓
Answering Agent
    ↓
Amazon Nova (Multimodal Analysis)
    ↓
Final Answer
```

### 3. Utility Functions (`utils.py`)

**Purpose**: Helper functions for setup and document processing

**Key Functions**:
- `setup_directories()`: Create project directories
- `get_device()`: Detect available compute device
- `convert_pdfs_to_images()`: Convert PDF pages to images
- `clear_directory()`: Clear directory contents
- `setup_logging()`: Configure logging
- `validate_setup()`: Validate configuration

### 4. Configuration (`config.py`)

**Purpose**: Centralized configuration management

**Key Settings**:
- **Paths**: PDF directory, model cache, etc.
- **Qdrant**: Host, port, collection name
- **ColPali**: Model name, batch size
- **Amazon Nova**: Model ID, AWS region
- **Processing**: Batch size, device selection

## Data Flow

### Indexing Phase

```
┌─────────┐
│PDF File │
└────┬────┘
     │
     ▼
┌──────────────────┐
│pdf2image         │
│Convert to PIL    │
└────┬─────────────┘
     │
     ▼
┌──────────────────────────────┐
│ Image Dataset                │
│ {doc_id, page_num, image}    │
└────┬─────────────────────────┘
     │
     ▼
┌──────────────────────────────┐
│ ColPali Processor            │
│ Extract image patches        │
└────┬─────────────────────────┘
     │
     ▼
┌──────────────────────────────┐
│ ColPali Model                │
│ Generate embeddings          │
│ torch.bfloat16 format        │
└────┬─────────────────────────┘
     │
     ▼
┌──────────────────────────────────┐
│ Qdrant Vector Database           │
│ Store embeddings + metadata      │
│ {id, vector, payload}            │
└──────────────────────────────────┘
```

### Query Phase

```
┌──────────────┐
│ User Query   │
└────┬─────────┘
     │
     ▼
┌──────────────────────────────┐
│ ColPali Processor            │
│ Process query text           │
└────┬─────────────────────────┘
     │
     ▼
┌──────────────────────────────┐
│ ColPali Model                │
│ Generate query embeddings    │
└────┬─────────────────────────┘
     │
     ▼
┌──────────────────────────────┐
│ Qdrant Vector Search         │
│ Compute ColBERT scores       │
│ Return top-K pages           │
└────┬─────────────────────────┘
     │
     ▼
┌──────────────────────────────┐
│ Matched Images               │
│ Retrieved document pages     │
└────┬─────────────────────────┘
     │
     ▼
┌──────────────────────────────┐
│ Amazon Nova (Multimodal)     │
│ Analyze images + context     │
│ Generate answer              │
└──────────────────────────────┘
```

## Technology Stack

### Models
- **ColPali v1.3**: Vision-language model for retrieval
  - Architecture: Vision encoder + LLM
  - Embedding size: 128 dimensions
  - Optimized for document understanding

- **Amazon Nova**: Multimodal language model
  - Supports text + image input
  - State-of-the-art generation
  - AWS Bedrock integration

### Infrastructure
- **Qdrant**: Vector database
  - Fast similarity search
  - Multivector support
  - In-disk storage

- **CrewAI**: Agent framework
  - Sequential task execution
  - Tool integration
  - Agent collaboration

### Libraries
- **PyTorch**: Deep learning
- **pdf2image**: PDF processing
- **HuggingFace**: Model hosting
- **boto3**: AWS integration
- **tqdm**: Progress tracking

## Key Design Decisions

### 1. Patch-Based Approach
- Divide documents into patches for detailed understanding
- Preserve spatial relationships
- Enable efficient vector representation

### 2. Multimodal Embeddings
- Combine visual and textual information
- Better handling of diagrams and charts
- Improved context preservation

### 3. Agent-Based Architecture
- Separation of concerns
- Reusable components
- Extensible design

### 4. Sequential Processing
- Retrieval → Analysis pipeline
- Clear workflow definition
- Easier debugging and optimization

## Performance Characteristics

### Memory Requirements
- **Model**: ~3GB (ColPali)
- **Batch Processing**: ~2-4GB per batch
- **Vector Database**: ~100KB per page

### Processing Time
- **Model Loading**: 30-60 seconds
- **Embedding Generation**: 1-2 seconds per page
- **Query Time**: 1-5 seconds

### Scalability
- Batch size adjustable based on hardware
- Qdrant handles millions of vectors
- Distributed processing possible with custom implementation

## Extension Points

### 1. Custom Tools
Add tools to agents for specialized tasks:
```python
@tool
def custom_tool(query: str):
    """Custom tool implementation"""
    pass
```

### 2. Custom Agents
Create specialized agents for different domains:
```python
custom_agent = Agent(
    role="Custom Role",
    goal="Custom Goal",
    tools=[custom_tools]
)
```

### 3. Reranking
Implement reranking for better retrieval:
```python
def rerank_results(results, query):
    # Custom reranking logic
    pass
```

### 4. Caching
Add result caching for performance:
```python
@cache
def retrieve(query):
    # Cached retrieval
    pass
```

## Error Handling

### Configuration Errors
- Missing API tokens
- Invalid paths
- Invalid model names

### Runtime Errors
- Connection failures (Qdrant)
- Out of memory
- Model loading failures

### Recovery Strategies
- Automatic retry with exponential backoff
- Graceful degradation
- Detailed error logging

## Security Considerations

### API Keys
- Store in environment variables
- Never commit to version control
- Use IAM roles in production

### Data Privacy
- Document content stored locally
- Metadata only in vector DB
- No external logging

### Access Control
- API authentication
- Rate limiting
- Audit logging

## Monitoring and Debugging

### Logging
- Structured logging throughout
- Different log levels
- File and console output

### Metrics
- Processing time
- Database statistics
- Memory usage

### Debugging
- Verbose mode
- Intermediate results
- Docker logs access

## Future Enhancements

1. **Multi-Language Support**
   - Multilingual embeddings
   - Language detection

2. **Document Formats**
   - DOCX, PPTX support
   - Web scraping
   - Database integration

3. **Advanced Retrieval**
   - Reranking models
   - Query expansion
   - Semantic caching

4. **Distributed Processing**
   - Horizontal scaling
   - Parallel indexing
   - Load balancing

5. **Advanced Agents**
   - Long-term memory
   - Learning from interactions
   - Custom tool learning
