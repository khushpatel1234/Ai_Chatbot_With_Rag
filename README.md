 AI Chatbot with RAG (Retrieval Augmented Generation)

A smart AI chatbot that combines the power of Google Gemini AI with Retrieval Augmented Generation (RAG) to provide accurate, context-aware responses based on your documents.

 🚀 Features

- Hybrid AI System: Uses RAG when relevant context is found, falls back to Gemini AI for general queries
- Document Processing: Automatically loads and indexes .txt files from a specified folder
- Similarity Scoring: Uses cosine similarity to determine context relevance (configurable threshold)
- Vector Search: FAISS-powered semantic search for efficient document retrieval
- Modern UI: Clean, responsive Streamlit interface
- Logging: Comprehensive logging for debugging and monitoring
- Persistent Storage: FAISS index is saved and reloaded for faster startup

 🏗️ Architecture

```
User Query → Document Retrieval (FAISS) → Similarity Check → Response Generation
                     ↓                           ↓
            Semantic Search              Threshold ≥ 60%?
                     ↓                           ↓
           Top 3 Similar Docs            Yes: RAG + Gemini
                     ↓                    No: Pure Gemini
           Context Embedding
```

 📋 Prerequisites

- Python 3.8 or higher
- Google Gemini API key
- At least 4GB RAM (for embeddings)

 🛠️ Installation

1. Create virtual environment
   ```bash
   python -m venv venv
   source venv/bin/activate   On Windows: venv\Scripts\activate
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Set up environment variables
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your Google API key:
   ```
   Google_api_key=your_gemini_api_key_here
   ```

4. Create documents folder
   ```bash
   mkdir folder
   ```
   Add your .txt files to this folder for RAG functionality.

 🚀 Usage

 Running the Application

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`

 Using the Chatbot

1. With Documents: Place .txt files in the `folder` directory. The bot will use these for context-aware responses.

2. Without Documents: The bot will function as a general-purpose AI assistant using Gemini.

3. Refreshing Documents: Use the "🔄 Refresh Documents" button in the sidebar to reload documents after adding new files.

 Configuration

You can modify these parameters in the code:

- Similarity Threshold: Change the `60` in `similarity_score >= 60` to adjust when RAG is used
- Document Count: Modify `k=3` in `similarity_search_by_vector()` to retrieve more/fewer documents
- Documents Folder: Update `documents_folder` parameter when initializing `AIChatBot`

 📁 Project Structure

```
ai-chatbot-rag/
├── app.py                  Main application file
├── requirements.txt        Python dependencies
├── .env.example           Environment variables template
├── .env                   Your environment variables (not in git)
├── folder/                Documents directory
│   ├── document1.txt
│   └── document2.txt
├── faiss_index/           Generated FAISS index (auto-created)
├── app.log               Application logs
└──README.md             This file

```

 🔧 Configuration Options

 Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `Google_api_key` | Your Google Gemini API key | Yes |

 Application Settings

| Setting | Default | Description |
|---------|---------|-------------|
| Similarity Threshold | 60% | Minimum similarity score to use RAG |
| Retrieved Documents | 3 | Number of documents to retrieve for context |
| Embedding Model | all-MiniLM-L6-v2 | Sentence transformer model |
| LLM Model | gemini-1.5-flash | Google Gemini model |

 🧪 How It Works

1. Document Loading: Text files are loaded from the specified folder using LangChain
2. Embedding Generation: Documents are converted to embeddings using SentenceTransformers
3. Vector Storage: Embeddings are stored in a FAISS index for fast similarity search
4. Query Processing: User queries are embedded and compared against document embeddings
5. Context Retrieval: Most similar documents are retrieved and similarity is calculated
6. Response Generation: 
   - If similarity ≥ 60%: Context + query sent to Gemini (RAG mode)
   - If similarity < 60%: Only query sent to Gemini (General AI mode)

 📊 Performance

- Cold Start: ~10-15 seconds (first time loading documents)
- Warm Start: ~2-3 seconds (with existing FAISS index)
- Query Response: ~1-3 seconds depending on context complexity
- Memory Usage: ~500MB-1GB depending on document corpus size


 🔮 Future Enhancements

- [ ] Support for multiple file formats (PDF, DOCX, CSV)
- [ ] Web scraping capabilities
- [ ] Multiple LLM provider support (OpenAI, Claude, etc.)
- [ ] Chat history and conversation memory
- [ ] Advanced document chunking strategies
- [ ] Multi-language support
- [ ] Docker containerization
- [ ] REST API endpoints
- [ ] User authentication and document isolation

 🐛 Troubleshooting

 Common Issues

FAISS Index Error
```bash
Error loading FAISS index: ...
```
Solution: Delete the `faiss_index` folder and restart the application.

API Key Error
```bash
Gemini API key is missing
```
Solution: Check your `.env` file and ensure `Google_api_key` is set correctly.

No Documents Found
```bash
No .txt files found in directory
```
Solution: Add .txt files to the `folder` directory and click "Refresh Documents".

Memory Issues
```bash
OutOfMemoryError
```


 🙏 Acknowledgments

- [Google Gemini](https://ai.google.dev/) for the powerful language model
- [FAISS](https://faiss.ai/) for efficient similarity search
- [LangChain](https://langchain.com/) for document processing utilities
- [Streamlit](https://streamlit.io/) for the amazing web framework
- [Sentence Transformers](https://www.sbert.net/) for semantic embeddings

