from dotenv import load_dotenv
import os
import re
from typing import TypedDict
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.documents import Document
from langchain_aws import ChatBedrock
from langgraph.graph import StateGraph, END

# === Load environment variables from .env file ===
load_dotenv()

# === Settings (can be configured via .env file) ===
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "uae_labor_law_33_2021")
AWS_REGION = os.getenv("AWS_REGION", "eu-central-1")
TITAN_MODEL_ID = os.getenv("TITAN_MODEL_ID", "amazon.titan-text-lite-v1")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))

# === Validate required environment variables ===
def validate_env_vars():
    """Check if required environment variables are set"""
    required_vars = {
        "AWS_ACCESS_KEY_ID": "Your AWS Access Key ID",
        "AWS_SECRET_ACCESS_KEY": "Your AWS Secret Access Key"
    }
    
    missing_vars = []
    for var_name, description in required_vars.items():
        if not os.getenv(var_name):
            missing_vars.append(f"{var_name} ({description})")
    
    if missing_vars:
        print("❌ Missing required environment variables:")
        for var in missing_vars:
            print(f"   - {var}")
        print("\nPlease create a .env file with these variables.")
        return False
    
    print("✅ All required environment variables are set")
    return True

# === Initialize ChromaDB client and collection ===
def initialize_chromadb():
    """Initialize ChromaDB with error handling"""
    try:
        print(f"[INFO] Connecting to existing ChromaDB at: {CHROMA_DIR}")
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        collection = client.get_collection(name=COLLECTION_NAME)
        print(f"✅ Successfully connected to ChromaDB with {collection.count()} documents")
        return client, collection
    except Exception as e:
        print(f"❌ Error connecting to ChromaDB: {e}")
        return None, None

# === Initialize embedding model ===
def initialize_embedding_model():
    """Initialize embedding model with error handling"""
    try:
        print(f"[INFO] Loading embedding model: {EMBEDDING_MODEL_NAME}")
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print("✅ Embedding model loaded successfully")
        return embedding_model
    except Exception as e:
        print(f"❌ Error loading embedding model: {e}")
        return None

# === Custom Retriever Class ===
class ChromaRetriever:
    def __init__(self, collection, embedding_model, k=5):
        self.collection = collection
        self.embedding_model = embedding_model
        self.k = k
    
    def get_relevant_documents(self, query: str) -> list[Document]:
        """Retrieve relevant documents from ChromaDB"""
        try:
            # Generate embedding for the query
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            # Query ChromaDB
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=self.k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Convert results to LangChain Document objects
            documents = []
            for i, doc_text in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i]
                distance = results['distances'][0][i]
                
                # Add distance to metadata for reference
                metadata['similarity_score'] = 1 - distance
                
                documents.append(Document(
                    page_content=doc_text,
                    metadata=metadata
                ))
            
            return documents
        except Exception as e:
            print(f"❌ Error retrieving documents: {e}")
            return []

# === Initialize Titan LLM ===
def initialize_titan_llm():
    """Initialize Titan LLM with configuration from .env"""
    try:
        print(f"[INFO] Initializing Titan LLM: {TITAN_MODEL_ID} in {AWS_REGION}")
        
        # Get additional model parameters from .env if available
        max_tokens = int(os.getenv("MAX_TOKENS", "2000"))
        top_p = float(os.getenv("TOP_P", "0.9"))
        
        llm = ChatBedrock(
            model_id=TITAN_MODEL_ID,
            model_kwargs={
                "temperature": TEMPERATURE,
                "maxTokenCount": max_tokens,
                "topP": top_p
            },
            region_name=AWS_REGION,
            # AWS credentials will be automatically loaded from environment
        )
        
        # Test the connection
        test_response = llm.invoke([HumanMessage(content="Hello")])
        print("✅ Titan LLM initialized and tested successfully")
        return llm
        
    except Exception as e:
        print(f"❌ Error initializing Titan LLM: {e}")
        print("Please check:")
        print("1. AWS credentials in .env file")
        print("2. Model access in Bedrock console")
        print("3. Region availability")
        return None

# === Prompting Setup ===
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", """
You are a helpful legal assistant specialized in Dubai's labour law.
You answer questions using only the context provided from the official Dubai Labour Law PDF.
Always be accurate, concise, and cite the article numbers where appropriate.
When referencing specific articles, use the format "Article X" for clarity.
""").strip()

# === LangGraph State ===
class AgentState(TypedDict):
    query: str
    context: str
    answer: str

# === Node 1: Retrieve context ===
def retrieve_node(state: AgentState) -> AgentState:
    query = state['query']
    docs = retriever.get_relevant_documents(query)
    
    # Enhanced context with article information
    context_parts = []
    for doc in docs:
        article_info = ""
        if 'article' in doc.metadata:
            article_info = f"[Article {doc.metadata['article']}] "
        
        context_parts.append(f"{article_info}{doc.page_content}")
    
    context = "\n\n".join(context_parts)
    return {"query": query, "context": context, "answer": ""}

# === Node 2: Generate answer ===
def generate_node(state: AgentState) -> AgentState:
    query = state["query"]
    context = state["context"]

    full_prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {query}"
    try:
        response = llm.invoke([HumanMessage(content=full_prompt)])
        return {"query": query, "context": context, "answer": response.content}
    except Exception as e:
        print(f"❌ Error generating response: {e}")
        return {"query": query, "context": context, "answer": f"Error: {str(e)}"}

# === Enhanced Chatbot Loop ===
def run_chatbot():
    print("\n=== Dubai Labour Law Chatbot (Powered by Amazon Titan) ===")
    print("🔧 Loading configuration from .env file...")
    
    # Validate environment variables
    if not validate_env_vars():
        return
    
    # Initialize components
    client, collection = initialize_chromadb()
    if not collection:
        return
    
    embedding_model = initialize_embedding_model()
    if not embedding_model:
        return
    
    global retriever, llm
    retriever = ChromaRetriever(collection, embedding_model, k=TOP_K_RESULTS)
    
    llm = initialize_titan_llm()
    if not llm:
        return
    
    # Create LangGraph
    try:
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", retrieve_node)
        graph.add_node("generate", generate_node)
        
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "generate")
        graph.set_finish_point("generate")
        
        chatbot = graph.compile()
        print("✅ LangGraph initialized successfully")
        
    except Exception as e:
        print(f"❌ Error creating LangGraph: {e}")
        return
    
    print("\n🎉 System ready!")
    print("📚 Using existing ChromaDB with article-based chunking")
    print("💡 Try asking about specific topics like 'employee rights', 'working hours', 'termination', etc.")
    print("\n" + "="*60)
    
    # Display current configuration
    print(f"📋 Current Configuration:")
    print(f"   - Model: {TITAN_MODEL_ID}")
    print(f"   - Region: {AWS_REGION}")
    print(f"   - Temperature: {TEMPERATURE}")
    print(f"   - Top K Results: {TOP_K_RESULTS}")
    print(f"   - ChromaDB: {CHROMA_DIR}")
    print("="*60)
    
    while True:
        try:
            user_input = input("\nAsk a legal question (or type 'exit'): ").strip()
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye! 👋")
                break
                
            print("\n🔍 Searching relevant articles...")
            result = chatbot.invoke({"query": user_input, "context": "", "answer": ""})
            
            print("\n=== Answer ===")
            print(result["answer"])
            
            # Optional: Show which articles were referenced
            if result["context"]:
                articles_mentioned = re.findall(r'\[Article (\d+(?:_\d+)?)\]', result["context"])
                if articles_mentioned:
                    unique_articles = list(set(articles_mentioned))
                    print(f"\n📋 Referenced articles: {', '.join(unique_articles)}")
                    
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

# === Run ===
if __name__ == "__main__":
    run_chatbot()


