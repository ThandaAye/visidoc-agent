# Intelligent Document Agent with Vision-Language Models

An advanced document processing system that combines **ColPali** (vision-based retrieval), **Amazon Nova** (multimodal language model), and **CrewAI** (agent orchestration) to create an intelligent document agent.

## 🎯 Overview

This project implements a vision-based RAG (Retrieval-Augmented Generation) system that can:
- Process documents (PDFs) visually, preserving layout and visual context
- Retrieve relevant pages using multimodal embeddings
- Generate accurate answers using both visual and textual information
- Orchestrate complex workflows through AI agents

## 🏗️ Architecture

### Components

1. **ColPali Retriever**
   - Vision-language model for document understanding
   - Converts document pages to multimodal embeddings
   - Patches-based approach preserving spatial relationships

2. **Qdrant Vector Database**
   - High-performance vector similarity search
   - Stores document embeddings for fast retrieval
   - Supports multivector queries with MAX_SIM comparator

3. **Amazon Nova**
   - Multimodal language model
   - Analyzes retrieved document pages
   - Generates context-aware answers

4. **CrewAI Framework**
   - Orchestrates two specialized agents:
     - **Knowledge Retriever Agent**: Finds relevant documents using ColPali + Qdrant
     - **Multimodal Knowledge Expert Agent**: Analyzes images and generates answers

## 📋 Prerequisites

- Python 3.10+
- macOS, Linux, or Windows
- 8GB+ RAM (16GB+ recommended for GPU acceleration)
- Docker (for Qdrant)
- HuggingFace account with API token

### Optional Requirements
- NVIDIA GPU with CUDA support (for faster inference)
- AWS account with Bedrock access (for Amazon Nova)
- Poppler (macOS: `brew install poppler`)

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Clone repository
cd /Users/tracythandaaye/Documents/workspace/personal/visidoc-agent

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your credentials
# - Add HuggingFace API token
# - Configure AWS credentials (for Amazon Nova)
# - Verify Qdrant connection settings
```

### 3. Start Qdrant Vector Database

```bash
# Run Qdrant in Docker
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant

# Dashboard available at: http://localhost:6333/dashboard
```

### 4. Prepare Documents

```bash
# Create pdf_data directory and add PDF files
mkdir -p pdf_data
# Copy your PDF files to pdf_data/
```

### 5. Index Documents

```bash
# Index all PDFs in pdf_data directory
python main.py --index
```

### 6. Query Documents

```bash
# Single query
python main.py --query "What is the main topic of the document?"

# Interactive mode
python main.py --interactive
```

## 📁 Project Structure

```
visidoc-agent/
├── main.py                    # Main entry point
├── config.py                  # Configuration settings
├── utils.py                   # Utility functions
├── colpali_retriever.py      # ColPali model wrapper
├── agent_crew.py             # CrewAI agents setup
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
├── pdf_data/                 # Input PDF files (created on first run)
├── matched_images/           # Retrieved document pages
├── model_cache/              # Downloaded models
├── qdrant_storage/           # Vector database storage
└── README.md                 # This file
```

## 💡 Usage Examples

### Example 1: Simple Query
```bash
python main.py --query "What are the main topics covered?"
```

### Example 2: Interactive Exploration
```bash
python main.py --interactive
# Then type queries one by one
```

### Example 3: Re-index Documents
```bash
python main.py --index --query "Your question here"
```

## 🔧 Configuration

Edit `config.py` to customize:
- Model selection (ColPali version)
- Batch size for processing
- Vector database settings
- AWS region for Amazon Nova

## 📊 How It Works

### Indexing Phase
1. **PDF to Images**: Convert PDF pages to high-resolution images
2. **Patch Creation**: Divide images into patches (32×32 patches per page)
3. **Embedding Generation**: Use ColPali to create multimodal embeddings
4. **Vector Storage**: Store embeddings in Qdrant with document metadata

### Querying Phase
1. **Query Embedding**: Convert user query to multimodal embeddings
2. **Similarity Scoring**: Compute ColBERT scoring matrix
3. **Top-K Retrieval**: Select most relevant document pages
4. **Agent Processing**: 
   - Retrieval Agent fetches relevant pages
   - Expert Agent analyzes images and generates answer

## 🎓 Key Concepts

### ColPali (Contextualized Patch-based Language Inference)
- Treats document pages as images
- Divides pages into patches
- Creates embeddings that preserve spatial relationships
- Uses vision-language models for semantic understanding

### Multimodal RAG
- Traditional RAG loses visual context
- ColPali preserves diagrams, charts, equations, layout
- Enables better understanding of complex documents

### CrewAI Agents
- Specialized agents for different tasks
- Sequential process: Retrieval → Analysis
- Can be extended with additional agents

## 🛠️ Troubleshooting

### Issue: "No PDF files found"
**Solution**: Place PDF files in the `pdf_data/` directory

### Issue: "HuggingFace token not set"
**Solution**: Add `HUGGING_FACE_TOKEN` to `.env` file

### Issue: "Qdrant connection refused"
**Solution**: Ensure Qdrant Docker container is running:
```bash
docker ps | grep qdrant
```

### Issue: Out of memory errors
**Solution**: 
- Reduce `BATCH_SIZE` in `config.py`
- Use CPU instead of GPU if not available
- Process documents in smaller batches

### Issue: Slow performance
**Solution**:
- Use GPU: Check if CUDA/MPS is available
- Reduce document size or number of pages
- Increase batch size for better throughput

## 📚 Advanced Usage

### Custom Agent Configuration
Edit `agent_crew.py` to modify agent behaviors, goals, and backstories.

### Custom Retrieval Logic
Modify `ColPaliRetriever.retrieve()` method to adjust retrieval parameters.

### Extending the System
- Add more specialized agents
- Implement custom tools
- Extend retrieval with reranking
- Add document preprocessing

## 🔐 Security Considerations

- Store API tokens in `.env` file (not in code)
- Add `.env` to `.gitignore`
- Use IAM roles for AWS credentials
- Implement API rate limiting in production

## 📈 Performance Metrics

Typical performance on standard hardware:
- **Indexing**: ~10-50 pages/minute (depending on GPU)
- **Query**: ~1-5 seconds (including retrieval + generation)
- **Storage**: ~100KB per page (with embeddings)

## 🔮 Future Improvements

- [ ] Support for more document formats (DOCX, PPTX, etc.)
- [ ] Batch query processing
- [ ] Query result caching
- [ ] Document update mechanisms
- [ ] Multi-language support
- [ ] Advanced reranking techniques
- [ ] Streaming response generation

## 📖 References

- [ColPali Paper](https://arxiv.org/abs/2407.01449)
- [ColPali GitHub](https://github.com/illuin-tech/colpali)
- [Qdrant Docs](https://qdrant.tech/documentation/)
- [CrewAI Documentation](https://docs.crewai.com/)
- [Amazon Bedrock](https://aws.amazon.com/bedrock/)
- [Original Article](https://dev.to/aws/beyond-text-building-intelligent-document-agents-with-vision-language-models-and-colpali-and-oc)

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## ❓ FAQ

**Q: Can I use with local models instead of Amazon Nova?**
A: Yes, modify the `config.py` and `agent_crew.py` to use open-source models via Ollama or HuggingFace.

**Q: What document formats are supported?**
A: Currently PDF. Other formats can be converted to PDF first.

**Q: How do I clear the vector database?**
A: Delete the `qdrant_storage/` directory and restart Qdrant.

**Q: Can I use with local Qdrant instead of Docker?**
A: Yes, adjust `QDRANT_HOST` in `config.py`.

## 📧 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing discussions
- Review the troubleshooting section

---

**Built with ❤️ using ColPali, Amazon Nova, and CrewAI**
