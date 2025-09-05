# Import required libraries
import streamlit as st  # Web app framework
import os  # Operating system interface
import glob  # File pattern matching
import google.generativeai as genai  # Google Gemini AI API
import logging  # Logging functionality
import numpy as np  # Numerical operations
from sklearn.metrics.pairwise import cosine_similarity  # Similarity calculations

# LangChain and related imports for document processing
from dotenv import load_dotenv  # Environment variable loading
from langchain_community.document_loaders import TextLoader  # Text file loader
from langchain_community.embeddings import SentenceTransformerEmbeddings  # Text embeddings
from langchain_community.vectorstores import FAISS  # Vector database

# Configure logging to write to both file and console
# This helps with debugging and monitoring application behavior
logging.basicConfig(
    level=logging.INFO,  # Set minimum log level
    format="%(asctime)s - %(levelname)s - %(message)s",  # Log message format
    handlers=[
        logging.FileHandler("app.log"),  # Write logs to file
        logging.StreamHandler()  # Also display logs in console
    ]
)

class AIChatBot:
    """
    Main chatbot class that implements RAG (Retrieval Augmented Generation)
    using Google Gemini AI and FAISS vector database for document-based Q&A
    """
    
    def __init__(self, documents_folder=None):
        """
        Initialize the chatbot with API configuration and document processing
        
        Args:
            documents_folder (str, optional): Path to folder containing documents
        """
        # Load environment variables from .env file
        # This allows secure storage of API keys outside the code
        load_dotenv()
        
        # Get Google API key from environment variables
        self.api_key = os.environ.get("Google_api_key")
        if not self.api_key:
            # Stop execution if API key is missing - required for Gemini AI
            st.error("Gemini API key is missing. Please check your .env file.")
            st.stop()
        
        # Configure Google Gemini AI with the API key
        genai.configure(api_key=self.api_key)
        # Initialize the Gemini model - using flash version for faster responses
        self.model = genai.GenerativeModel("gemini-1.5-flash")

        # Set the path where documents are stored
        # Default path can be overridden when creating the bot instance
        self.documents_folder = documents_folder or "/Users/khushpatel/Desktop/kp1/folder"
        
        # Path where FAISS vector index will be saved for persistence
        # This avoids rebuilding the index every time the app starts
        self.index_path = "faiss_index"

        # Initialize or load the FAISS vector database
        # This contains embeddings of all documents for similarity search
        self.vectorbase = self.load_or_build_vectorbase()

    def load_documents(self):
        """
        Load all .txt documents from the specified folder
        
        Returns:
            list: List of loaded document objects from LangChain
        """
        docs = []  # Initialize empty list to store documents
        
        # Check if the documents folder exists
        if not os.path.exists(self.documents_folder):
            logging.warning(f"Folder '{self.documents_folder}' does not exist.")
            st.warning(f"Documents folder not found: {self.documents_folder}")
            return docs
        
        # Create file pattern to find all .txt files in the folder
        pattern = os.path.join(self.documents_folder, "*.txt")
        txt_files = glob.glob(pattern)  # Get list of matching files
        
        # Check if any .txt files were found
        if not txt_files:
            logging.warning(f"No .txt files found in '{self.documents_folder}' directory.")
            st.info(f"No .txt files found in: {self.documents_folder}")
            return docs
        
        logging.info(f"Found {len(txt_files)} .txt files in {self.documents_folder}")
        
        # Process each text file
        for filepath in txt_files:
            try:
                # Use LangChain's TextLoader to handle file loading and chunking
                loader = TextLoader(filepath, encoding='utf-8')
                loaded_docs = loader.load()  # Load document content
                docs.extend(loaded_docs)  # Add to main document list
                logging.info(f"Successfully loaded document: {os.path.basename(filepath)} ({len(loaded_docs)} chunks)")
            except Exception as e:
                # Log error but continue processing other files
                logging.error(f"Error loading {filepath}: {e}")
                continue
        
        logging.info(f"Total documents loaded: {len(docs)}")
        return docs

    def load_or_build_vectorbase(self):
        """
        Load existing FAISS index or build a new one from documents
        
        Returns:
            FAISS: Vector database instance or None if no documents available
        """
        # Initialize embedding function using SentenceTransformers
        # This model converts text to numerical vectors for similarity comparison
        embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        # Try to load existing FAISS index if it exists
        if os.path.exists(self.index_path):
            try:
                logging.info("Loading existing FAISS index...")
                return FAISS.load_local(
                    self.index_path, 
                    embedding_function, 
                    allow_dangerous_deserialization=True  # Required for loading saved index
                )
            except Exception as e:
                # If loading fails, we'll rebuild the index
                logging.error(f"Error loading FAISS index: {e}")
                logging.info("Rebuilding FAISS index...")

        # Build new FAISS index from documents
        logging.info("FAISS index not found or corrupted. Creating new one...")
        documents = self.load_documents()  # Load all documents

        # If no documents are available, return None (bot will work without RAG)
        if not documents:
            logging.warning("No documents found! Using Gemini directly without RAG.")
            return None

        try:
            # Create FAISS vector store from documents and embeddings
            vectorstore = FAISS.from_documents(documents, embedding_function)
            # Save the index to disk for future use
            vectorstore.save_local(self.index_path)
            logging.info("FAISS index created and saved successfully.")
            return vectorstore
        except Exception as e:
            logging.error(f"Error creating FAISS index: {e}")
            return None

    def compute_similarity(self, query_embedding, context_embedding):
        """
        Calculate cosine similarity between query and context embeddings
        
        Args:
            query_embedding (list): Vector representation of user query
            context_embedding (list): Vector representation of retrieved context
            
        Returns:
            float: Similarity score from 0 to 100 (percentage)
        """
        try:
            # Calculate cosine similarity (returns value between -1 and 1)
            similarity = cosine_similarity([query_embedding], [context_embedding])[0][0]
            # Convert to percentage (0-100 scale)
            return similarity * 100
        except Exception as e:
            logging.error(f"Error computing similarity: {e}")
            return 0  # Return 0 if calculation fails

    def retrieve_context(self, query):
        """
        Find relevant document context for the user's query using FAISS
        
        Args:
            query (str): User's question or query
            
        Returns:
            tuple: (context_string, similarity_score)
        """
        # If no vector database is available, skip context retrieval
        if self.vectorbase is None:
            logging.info("No vectorbase available, skipping context retrieval")
            return "", 0  # Return empty context

        try:
            logging.info(f"Query: {query}")

            # Create embedding function (same as used for building index)
            embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
            # Convert user query to vector embedding
            query_embedding = embedding_function.embed_query(query)

            # Search for similar documents in FAISS index
            # k=3 means retrieve top 3 most similar document chunks
            retrieved_docs = self.vectorbase.similarity_search_by_vector(query_embedding, k=3)
            
            if not retrieved_docs:
                logging.info("No similar documents found")
                return "", 0

            # Combine content from all retrieved documents into single context
            context = " ".join([doc.page_content for doc in retrieved_docs])

            # Calculate similarity between query and retrieved context
            # This helps determine if the context is actually relevant
            context_embedding = embedding_function.embed_query(context)
            similarity_score = self.compute_similarity(query_embedding, context_embedding)

            # Log context preview for debugging (truncate if too long)
            if len(context) > 200:
                logging.info(f"Retrieved Context Preview: {context[:200]}...")
            else:
                logging.info(f"Retrieved Context: {context}")
            logging.info(f"Similarity Score: {similarity_score:.2f}%")

            return context, similarity_score
        
        except Exception as e:
            logging.error(f"Error retrieving context: {e}")
            return "", 0  # Return empty context on error

    def get_response(self, question):
        """
        Generate AI response using Gemini, with or without document context
        
        Args:
            question (str): User's question
            
        Returns:
            str: Generated AI response
        """
        try:
            # Retrieve relevant context from documents
            context, similarity_score = self.retrieve_context(question)

            # Use context only if similarity score is high enough (60% threshold)
            # This prevents using irrelevant context that might confuse the AI
            if similarity_score >= 60 and context:
                # Create RAG prompt with context and question
                prompt = f"""Context: {context}

Question: {question}

Please answer the question based on the provided context. If the information needed to answer the question is not available in the context, respond with 'The query cannot be answered with the provided context.'

Answer:"""
               
            else:
                # Use Gemini without RAG if similarity is too low or no context
                prompt = question
                
            logging.info(f"User submitted query: {prompt}")
            
            # Generate response using Gemini AI
            response = self.model.generate_content(prompt)
            
            # Check if response was generated successfully
            if response and response.text:
                return response.text
            else:
                return "I couldn't generate a response. Please try rephrasing your question."
                
        except Exception as e:
            logging.error(f"Error generating response: {e}")
            return f"Sorry, I encountered an error: {str(e)}"

# Initialize the chatbot only once using Streamlit session state
# This prevents reinitializing on every page refresh/interaction
if 'bot' not in st.session_state:
    try:
        st.session_state.bot = AIChatBot()
    except Exception as e:
        st.error(f"Failed to initialize the chatbot: {str(e)}")
        st.stop()

# Streamlit UI Configuration
st.set_page_config(page_title="Q&A BOT", page_icon="🤖", layout="centered")

# Custom CSS styling for the web interface
st.markdown("""
    <style>
        .main-title { 
            text-align: center; 
            font-size: 30px; 
            font-weight: bold; 
            color: #4A90E2; 
            margin-bottom: 20px;
        }
        .response-box { 
            background-color: #f0f2f6; 
            padding: 15px; 
            border-radius: 10px; 
            font-size: 16px; 
            color: black; 
            margin-top: 10px;
        }
        .warning-box {
            background-color: #fff3cd;
            border: 1px solid #ffeaa7;
            color: #856404;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
        }
    </style>
    """, unsafe_allow_html=True)

# Main title and description
st.markdown("<h1 class='main-title'>Your AI Assistant 🤖</h1>", unsafe_allow_html=True)
st.write("Ask me anything! I can help with Q&A, text generation, and code generation.")

# Display document loading status to user
if st.session_state.bot.vectorbase is None:
    # Show warning if no documents were loaded
    st.markdown(f"""
    <div class='warning-box'>
        <strong>Note:</strong> No documents were found in the documents folder: 
        <code>{st.session_state.bot.documents_folder}</code><br>
        The bot will use Gemini AI directly without document context. 
        To enable document-based Q&A, add .txt files to the folder and click 'Refresh Documents' in the sidebar.
    </div>
    """, unsafe_allow_html=True)
else:
    # Show success message if documents were loaded
    st.success(f"✅ Documents loaded from: {st.session_state.bot.documents_folder}")

# Main input field for user queries
input_text = st.text_input("Enter your query:", key="input", placeholder="Type your question here...")

# Submit button and response generation
if st.button("Submit", key="submit", help="Click to generate a response"):
    # Check if user entered a valid query
    if input_text and input_text.strip():
        # Show loading spinner while generating response
        with st.spinner("Generating response..."):
            response = st.session_state.bot.get_response(input_text.strip())
        
        # Display the generated response
        st.subheader("Response")
        st.markdown(f"<div class='response-box'>{response}</div>", unsafe_allow_html=True)
    else:
        # Show warning if no query was entered
        st.warning("Please enter a valid query.")

# Sidebar with application information and controls
with st.sidebar:
    st.header("About")
    st.write("This AI chatbot uses:")
    st.write("• Google Gemini AI")  # Main AI model
    st.write("• FAISS for document similarity")  # Vector database
    st.write("• RAG (Retrieval Augmented Generation)")  # Architecture type
    
    # Show current documents folder path
    st.subheader("Documents Folder")
    st.code(st.session_state.bot.documents_folder)
    
    # Display document database status
    if st.session_state.bot.vectorbase is not None:
        st.success("✅ Document database loaded")
    else:
        st.error("❌ No documents loaded")
        
    # Button to refresh/reload documents without restarting the app
    if st.button("🔄 Refresh Documents"):
        # Rebuild the vector database with current documents
        st.session_state.bot.vectorbase = st.session_state.bot.load_or_build_vectorbase()
        # Refresh the page to show updated status
        st.rerun()