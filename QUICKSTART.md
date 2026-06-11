# Quick Start Guide

## 5-Minute Setup

### 1. Install Dependencies
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
# Copy and edit environment file
cp .env.example .env

# Add your HuggingFace token to .env:
# HUGGING_FACE_TOKEN=hf_xxxxxxxxxxxx
```

### 3. Start Vector Database
```bash
# Option A: Using Docker Compose (recommended)
docker-compose up -d

# Option B: Using Docker directly
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant

# Option C: Using Make
make docker-up
```

### 4. Add Documents
```bash
# Create pdf_data directory (already done by setup.sh)
mkdir -p pdf_data

# Copy your PDF files to pdf_data/
cp /path/to/your/documents.pdf pdf_data/
```

### 5. Index Documents
```bash
# Option A: Using Python
python main.py --index

# Option B: Using Make
make index
```

### 6. Query Documents
```bash
# Option A: Single query
python main.py --query "What is the main topic?"

# Option B: Interactive mode
python main.py --interactive

# Option C: Using Make
make query Q="What is the main topic?"
```

## Common Commands

### Using Python directly:
```bash
# Index documents
python main.py --index

# Single query
python main.py --query "Your question here"

# Interactive mode
python main.py --interactive

# Index and query
python main.py --index --query "Your question"
```

### Using Make:
```bash
# Setup everything
make setup

# Start Qdrant
make docker-up

# Stop Qdrant
make docker-down

# Index documents
make index

# Query with specific text
make query Q="Your question here"

# Interactive mode
make interactive

# View Qdrant logs
make docker-logs
```

### Using Docker Compose:
```bash
# Start services
docker-compose up -d

# Stop services
docker-compose down

# View logs
docker-compose logs -f qdrant

# Restart services
docker-compose restart
```

## Troubleshooting

### Issue: "No module named 'colpali_engine'"
```bash
pip install colpali-engine
```

### Issue: "Cannot connect to Qdrant"
```bash
# Check if Qdrant is running
docker ps | grep qdrant

# Start Qdrant if not running
docker-compose up -d
```

### Issue: "HUGGING_FACE_TOKEN not set"
1. Get token from https://huggingface.co/settings/tokens
2. Edit `.env` file
3. Add: `HUGGING_FACE_TOKEN=your_token_here`

### Issue: Out of memory
- Reduce `BATCH_SIZE` in `config.py`
- Use smaller PDFs
- Process documents one at a time

### Issue: Slow performance
- Enable GPU in `config.py` if available
- Increase `BATCH_SIZE` for better throughput
- Use `docker stats` to monitor resource usage

## Next Steps

1. **Explore the System**
   - Start with example PDFs
   - Test with different queries
   - Check retrieved images in `matched_images/`

2. **Customize**
   - Edit agent behaviors in `agent_crew.py`
   - Adjust retrieval parameters in `config.py`
   - Implement custom tools

3. **Monitor**
   - Check Qdrant dashboard at http://localhost:6333/dashboard
   - View logs with `docker-compose logs`
   - Monitor resource usage with `docker stats`

4. **Scale**
   - Add more documents
   - Implement batch processing
   - Set up monitoring and logging

## File Locations

- **Main code**: `main.py`
- **Configuration**: `config.py`
- **Utilities**: `utils.py`
- **Retriever**: `colpali_retriever.py`
- **Agents**: `agent_crew.py`
- **Documents**: `pdf_data/`
- **Retrieved pages**: `matched_images/`
- **Models cache**: `model_cache/`
- **Vector DB**: `qdrant_storage/`

## Example Use Cases

### Educational Content
```bash
python main.py --query "What are the key concepts?"
```

### Research Papers
```bash
python main.py --query "What are the main findings?"
```

### Technical Documentation
```bash
python main.py --query "How do I configure X?"
```

### Meeting Notes
```bash
python main.py --query "What were the action items?"
```

## Performance Tips

1. **For Fast Indexing**
   - Increase `BATCH_SIZE` in `config.py`
   - Use GPU acceleration if available
   - Process documents in parallel (future enhancement)

2. **For Fast Queries**
   - Adjust `top_k` parameter in retrieval
   - Enable caching (future enhancement)
   - Use smaller documents

3. **For Accurate Results**
   - Use higher quality PDFs
   - Ensure proper document layout preservation
   - Adjust `top_k` to retrieve more candidates

## Resources

- [ColPali Documentation](https://github.com/illuin-tech/colpali)
- [Qdrant Docs](https://qdrant.tech/documentation/)
- [CrewAI Documentation](https://docs.crewai.com/)
- [Original Article](https://dev.to/aws/beyond-text-building-intelligent-document-agents-with-vision-language-models-and-colpali-and-oc)

## Support

For issues:
1. Check README.md for detailed documentation
2. Review this Quick Start Guide
3. Check troubleshooting section
4. Review logs with `docker-compose logs`

---

**Happy documenting! 🚀**
