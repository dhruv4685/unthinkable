from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os
from pathlib import Path
from dotenv import load_dotenv # <<< ADDED: To load environment variables

# Vector store and embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.schema import Document

# LLM Integration
import google.generativeai as genai
# from anthropic import Anthropic # <<< REMOVED: Anthropic import

# Load environment variables from .env file
load_dotenv() # <<< ADDED: To load GEMINI_API_KEY

app = FastAPI(title="Knowledge Base Search Engine")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
UPLOAD_DIR = Path("uploaded_documents")
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_STORE_PATH = "vector_store"

# Initialize embeddings model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

# Global vector store
vector_store = None

# Models
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3
    # REMOVED: llm_provider field, as we only support Gemini now.

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    retrieved_chunks: List[str]

class DocumentInfo(BaseModel):
    filename: str
    num_chunks: int
    status: str

# Helper Functions
def load_document(file_path: Path) -> List[Document]:
    """Load document based on file type"""
    if file_path.suffix.lower() == '.pdf':
        loader = PyPDFLoader(str(file_path))
    elif file_path.suffix.lower() in ['.txt', '.md']:
        loader = TextLoader(str(file_path))
    else:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")
    
    return loader.load()

def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)

def create_vector_store(chunks: List[Document]):
    """Create or update vector store"""
    global vector_store
    
    if vector_store is None:
        vector_store = FAISS.from_documents(chunks, embeddings)
    else:
        vector_store.add_documents(chunks)
    
    # Save vector store
    vector_store.save_local(VECTOR_STORE_PATH)

def load_vector_store():
    """Load existing vector store"""
    global vector_store
    if Path(VECTOR_STORE_PATH).exists():
        vector_store = FAISS.load_local(
            VECTOR_STORE_PATH, 
            embeddings,
            allow_dangerous_deserialization=True
        )

# MODIFIED: Only one generation function now, no need for the 'provider' check
def generate_answer(query: str, context: str) -> str:
    """Generate answer using Google Gemini"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not set in environment.")
        
    # Configure Gemini and call the model
    genai.configure(api_key=api_key)
    # Using 'gemini-2.5-flash' as it's typically faster and more cost-effective than 'gemini-pro'
    model = genai.GenerativeModel('gemini-2.5-flash') 
    
    prompt = f"""You are a helpful assistant answering questions based on provided documents.

Context from documents:
{context}

User Question: {query}

Instructions:
- Answer the question using ONLY the information from the context above
- If the context doesn't contain enough information, say "I don't have enough information in the provided documents to answer this question."
- Be concise and accurate
- Cite specific details from the context when possible

Answer:"""
    
    response = model.generate_content(prompt)
    return response.text

# REMOVED: generate_answer_claude function is deleted.

# API Endpoints
@app.get("/")
async def root():
    return {
        "message": "Knowledge Base Search Engine API (Gemini Only)", # MODIFIED Message
        "endpoints": {
            "upload": "/upload",
            "query": "/query",
            "documents": "/documents",
            "health": "/health"
        }
    }

@app.post("/upload", response_model=DocumentInfo)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document"""
    try:
        # Save uploaded file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # Load and process document
        documents = load_document(file_path)
        chunks = split_documents(documents)
        
        # Add to vector store
        create_vector_store(chunks)
        
        return DocumentInfo(
            filename=file.filename,
            num_chunks=len(chunks),
            status="success"
        )
    
    except Exception as e:
        # We need to ensure we delete the file if processing fails, but for simplicity 
        # in this tutorial, we'll keep the basic error handler.
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """Query the knowledge base"""
    global vector_store
    
    if vector_store is None:
        load_vector_store()
    
    if vector_store is None:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload documents first."
        )
    
    try:
        # Retrieve relevant chunks
        docs = vector_store.similarity_search(request.query, k=request.top_k)
        
        if not docs:
            return QueryResponse(
                answer="No relevant information found in the knowledge base.",
                sources=[],
                retrieved_chunks=[]
            )
        
        # Prepare context
        context = "\n\n".join([f"Chunk {i+1}:\n{doc.page_content}" 
                               for i, doc in enumerate(docs)])
        
        # Call the single generation function
        answer = generate_answer(request.query, context)
        
        # Prepare sources
        sources = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "content_preview": doc.page_content[:200] + "..."
            }
            for doc in docs
        ]
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            retrieved_chunks=[doc.page_content for doc in docs]
        )
    
    except HTTPException as e:
        # Re-raise explicit HTTP errors (like missing API key)
        raise e
    except Exception as e:
        # Catch all other exceptions
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.get("/documents")
async def list_documents():
    """List all uploaded documents"""
    documents = list(UPLOAD_DIR.glob("*"))
    return {
        "documents": [doc.name for doc in documents],
        "count": len(documents)
    }

@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete a document"""
    file_path = UPLOAD_DIR / filename
    if file_path.exists():
        file_path.unlink()
        return {"message": f"Document {filename} deleted successfully"}
    raise HTTPException(status_code=404, detail="Document not found")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "vector_store_loaded": vector_store is not None,
        "documents_count": len(list(UPLOAD_DIR.glob("*")))
    }

if __name__ == "__main__":
    # Load existing vector store on startup
    load_vector_store()
    uvicorn.run(app, host="0.0.0.0", port=8000)