from dataclasses import dataclass
from typing import TypedDict, Dict
import os
import re
import json
import logging
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_aws import ChatBedrock
from langgraph.graph import StateGraph
from retry import retry

# === Setup Logging ===
logging.basicConfig(filename="agent.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# === Configuration Class ===
@dataclass
class Config:
    chroma_dir: str = os.getenv("CHROMA_DIR", "./chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "tunisian_labor_code")
    aws_region: str = os.getenv("AWS_REGION", "eu-central-1")
    titan_model_id: str = os.getenv("TITAN_MODEL_ID", "amazon.titan-text-lite-v1")
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    top_k_results: int = int(os.getenv("TOP_K_RESULTS", "5"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.1"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "4000"))
    top_p: float = float(os.getenv("TOP_P", "0.9"))
    system_prompt: str = os.getenv("SYSTEM_PROMPT", """
        You are a helpful legal assistant specialized in Tunisian Labour Code (مجلة الشغل).
        Answer questions using only the context provided from the official Tunisian Labour Law documents.
        Always be accurate, concise, and cite article numbers in the format "Article X".
        Do not assist with contract detail collection; focus only on legal queries.
        """).strip()

# === Contract Types and Template Mapping ===
CONTRACT_TYPES = {
    "1": {"name": "عقد شغل محدد المدة", "template": os.path.join("template", "CDD_AR_mdlxkl_s6a3nf_ogkj9c_krype6_w3asiw_vlgwsh_tu4lqs.txt")},
    "2": {"name": "عقد شغل غير محدد المدة", "template": os.path.join("template", "CDI_AR_plgb8e_oqtr7w_a5iix4.txt")},
    "3": {"name": "عقد عمل حر", "template": os.path.join("template", "Freelance_AR_lwskmb_jglzlz_pyn2kf.txt")}
}

# === Conversation History ===
conversation_history = []

# === Initialize ChromaDB ===
@retry(tries=3, delay=2, backoff=2)
def initialize_chromadb(config: Config):
    try:
        logging.info(f"Connecting to ChromaDB at: {config.chroma_dir}")
        client = chromadb.PersistentClient(path=config.chroma_dir)
        collection = client.get_collection(name=config.collection_name)
        logging.info(f"Connected to ChromaDB with {collection.count()} documents")
        return client, collection
    except Exception as e:
        logging.error(f"Error connecting to ChromaDB: {e}")
        raise

# === Initialize Embedding Model ===
@retry(tries=3, delay=2, backoff=2)
def initialize_embedding_model(config: Config):
    try:
        logging.info(f"Loading embedding model: {config.embedding_model_name}")
        model = SentenceTransformer(config.embedding_model_name)
        logging.info("Embedding model loaded successfully")
        return model
    except Exception as e:
        logging.error(f"Error loading embedding model: {e}")
        raise

# === Initialize Titan LLM ===
@retry(tries=3, delay=2, backoff=2)
def initialize_titan_llm(config: Config):
    try:
        logging.info(f"Initializing Titan LLM: {config.titan_model_id} in {config.aws_region}")
        llm = ChatBedrock(
            model_id=config.titan_model_id,
            model_kwargs={
                "temperature": config.temperature,
                "maxTokenCount": config.max_tokens,
                "topP": config.top_p
            },
            region_name=config.aws_region
        )
        test_response = llm.invoke([HumanMessage(content="Hello")])
        logging.info("Titan LLM initialized and tested successfully")
        return llm
    except Exception as e:
        logging.error(f"Error initializing Titan LLM: {e}")
        raise

# === Custom Retriever Class ===
class ChromaRetriever:
    def __init__(self, collection, embedding_model, k=5):
        self.collection = collection
        self.embedding_model = embedding_model
        self.k = k
    
    def get_relevant_documents(self, query: str) -> list[Document]:
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=self.k,
                include=["documents", "metadatas", "distances"]
            )
            documents = []
            for i, doc_text in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i]
                metadata['similarity_score'] = 1 - results['distances'][0][i]
                documents.append(Document(page_content=doc_text, metadata=metadata))
            return documents
        except Exception as e:
            logging.error(f"Error retrieving documents: {e}")
            return []

# === State Definition ===
class AgentState(TypedDict):
    query: str
    context: str
    structured_info: dict
    answer: str
    details_collected: bool
    contract_type: str

# === Node 1: Retrieve Context ===
def retrieve_node(state: AgentState) -> AgentState:
    global retriever
    query = state['query']
    docs = retriever.get_relevant_documents(query)

    context_parts = []
    structured_info = state.get("structured_info", {"articles": [], "details": {}})

    for doc in docs:
        article_info = f"[Article {doc.metadata.get('article', 'N/A')}]"
        context_parts.append(f"{article_info} {doc.page_content}")
        structured_info["articles"].append(doc.metadata.get('article', 'N/A'))

    context = "\n\n".join(context_parts)
    return {
        "query": query,
        "context": context,
        "structured_info": structured_info,
        "answer": "",
        "details_collected": state["details_collected"],
        "contract_type": state["contract_type"]
    }

# === Node 2: Generate Answer ===
def generate_node(state: AgentState) -> AgentState:
    global llm
    query = state["query"]
    context = state["context"]
    structured_info = state["structured_info"]

    full_prompt = f"{config.system_prompt}\n\nContext:\n{context}\n\nQuestion: {query}"
    try:
        response = llm.invoke([HumanMessage(content=full_prompt)])
        return {
            "query": query,
            "context": context,
            "structured_info": structured_info,
            "answer": response.content,
            "details_collected": state["details_collected"],
            "contract_type": state["contract_type"]
        }
    except Exception as e:
        logging.error(f"Error generating response: {e}")
        return {
            "query": query,
            "context": context,
            "structured_info": structured_info,
            "answer": f"Error: {str(e)}",
            "details_collected": state["details_collected"],
            "contract_type": state["contract_type"]
        }

# === Validate Query ===
def validate_query(query: str) -> bool:
    if not query or len(query.strip()) < 3:
        print("❌ Query is too short or empty. Please provide a detailed question about Tunisian Labour Code.")
        return False
    return True

# === Save Conversation ===
def save_conversation(interaction: dict):
    try:
        with open("conversation_log.json", "a", encoding="utf-8") as f:
            json.dump(interaction, f, ensure_ascii=False)
            f.write("\n")
        logging.info("Conversation saved successfully")
    except Exception as e:
        logging.error(f"Error saving conversation: {e}")

# === Read Template and Extract Placeholders ===
def read_template(template_path: str) -> list:
    try:
        if not os.path.exists(template_path):
            logging.error(f"Template file {template_path} not found")
            print(f"❌ Template file {template_path} not found. Available templates:")
            templates_dir = os.path.join(os.getcwd(), "template")
            available_templates = [f for f in os.listdir(templates_dir) if f.endswith('.txt')]
            for t in available_templates:
                print(f"  - {t}")
            return []

        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()

        print("DEBUG: Template file content preview:")
        print(template[:500])  # show first 500 chars

        placeholders = re.findall(r'\[إدراج ([^\]]+)\]', template)
        print(f"DEBUG: Found placeholders: {placeholders}")

        fields = [p.replace(" ", "_") for p in placeholders]
        seen = set()
        unique_fields = [f for f in fields if not (f in seen or seen.add(f))]
        logging.info(f"Extracted placeholders: {unique_fields}")
        return unique_fields

    except Exception as e:
        logging.error(f"Error reading template: {e}")
        print(f"❌ Error reading template: {e}")
        return []


# === Generate Prompts from Placeholders ===
def generate_prompts(fields: list) -> Dict[str, str]:
    prompts = {}
    for field in fields:
        prompt_text = f"Please provide the {field.replace('_', ' ')}: "
        prompts[field] = prompt_text
    return prompts

# === Guided Information Collection ===
def collect_contract_details(template_path: str, contract_type: str) -> dict:
    details = {"contract_type": contract_type}
    placeholders = read_template(template_path)  # use read_template for consistency
    
    if not placeholders:
        print(f"❌ No valid placeholders found in template {template_path}. Aborting detail collection.")
        return details

    prompts = generate_prompts(placeholders)

    print("\n=== Mandatory Contract Details Collection ===")
    print(f"📝 Please provide all required details for the {contract_type}.")

    for field, prompt in prompts.items():
        while True:
            value = input(prompt).strip()
            if value:
                # Simple validations:
                if "مبلغ" in field and not value.replace(".", "").isdigit():
                    print("❌ Amount must be a number (e.g., 1500).")
                    continue
                if "تاريخ" in field and not re.match(r"\d{4}-\d{2}-\d{2}", value):
                    print("❌ Date must be in YYYY-MM-DD format (e.g., 2025-07-01).")
                    continue
                if "عدد" in field and not value.isdigit():
                    print("❌ Number must be a digit (e.g., 6).")
                    continue
                details[field] = value
                logging.info(f"Collected {field}: {value}")
                break
            print(f"❌ {field.replace('_', ' ')} is required.")

    # Allow corrections
    while True:
        print("\n📋 Collected Details:")
        print(f"{'Field':<30} | {'Value':<50}")
        print("-" * 80)
        for field, value in details.items():
            print(f"{field.replace('_', ' '):<30} | {value:<50}")
        correction = input("\nWould you like to correct any field? (yes/no): ").strip().lower()
        if correction != "yes":
            break
        correction = input("\nAvailable fields to correct:\n" + "\n".join([f"{i+1}. {f.replace('_', ' ')}" for i, f in enumerate(details.keys())]) + "\nEnter the number of the field to correct (or 'cancel'): ").strip().lower()
        if correction == "cancel":
            break
        try:
            field_index = int(correction) - 1
            field_to_correct = list(details.keys())[field_index]
            prompt = prompts.get(field_to_correct, f"Please provide the {field_to_correct.replace('_', ' ')}: ")
            while True:
                value = input(prompt).strip()
                if value:
                    if "مبلغ" in field_to_correct and not value.replace(".", "").isdigit():
                        print("❌ Amount must be a number (e.g., 1500 or 15000).")
                        continue
                    if "تاريخ" in field_to_correct and not re.match(r"\d{4}-\d{2}-\d{2}", value):
                        print("❌ Date must be in YYYY-MM-DD format (e.g., 2025-07-01).")
                        continue
                    if "عدد" in field_to_correct and not value.isdigit():
                        print("❌ Number must be a digit (e.g., 6).")
                        continue
                    details[field_to_correct] = value
                    logging.info(f"Corrected {field_to_correct}: {value}")
                    break
                print(f"❌ {field_to_correct.replace('_', ' ')} is required.")
        except Exception:
            print("❌ Invalid field selection. Please enter a valid number.")
            continue
    return details

# === Validate Environment Variables ===
def validate_env_vars():
    required_vars = {
        "AWS_ACCESS_KEY_ID": "AWS Access Key ID",
        "AWS_SECRET_ACCESS_KEY": "AWS Secret Access Key"
    }
    missing_vars = [f"{var} ({desc})" for var, desc in required_vars.items() if not os.getenv(var)]
    if missing_vars:
        print("❌ Missing environment variables:")
        for var in missing_vars:
            print(f"   - {var}")
        print("\nPlease set these in a .env file.")
        return False
    logging.info("All required environment variables are set")
    return True

# === Main Chatbot Loop ===
def run_chatbot():
    global config, retriever, llm

    load_dotenv()
    config = Config()

    print("\n=== Tunisian Labour Law Information Agent ===")
    print("🔧 Loading configuration from .env file...")

    if not validate_env_vars():
        return

    try:
        client, collection = initialize_chromadb(config)
        embedding_model = initialize_embedding_model(config)
        retriever = ChromaRetriever(collection, embedding_model, k=config.top_k_results)
        llm = initialize_titan_llm(config)
    except Exception as e:
        print(f"❌ Failed to initialize components: {e}")
        return

    try:
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", retrieve_node)
        graph.add_node("generate", generate_node)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "generate")
        chatbot = graph.compile()
        logging.info("LangGraph initialized successfully")
    except Exception as e:
        print(f"❌ Error creating LangGraph: {e}")
        return

    # Greet and select contract type
    print("\nHi, how can I help you today? 😊")
    print("Please select the type of contract you need:")
    for key, info in CONTRACT_TYPES.items():
        print(f"{key}. {info['name']}")
    while True:
        contract_choice = input("\nEnter the number of the contract type (1-3): ").strip()
        if contract_choice in CONTRACT_TYPES:
            contract_type = CONTRACT_TYPES[contract_choice]["name"]
            template_path = CONTRACT_TYPES[contract_choice]["template"]
            print(f"\nSelected: {contract_type}")
            break
        print("❌ Invalid choice. Please enter a number between 1 and 3.")

    # Mandatory contract details collection
    details = collect_contract_details(template_path, contract_type)

    interaction = {
        "question": f"Selected contract type: {contract_type}",
        "answer": "Details collected successfully",
        "structured_info": {"articles": [], "details": details},
        "referenced_articles": [],
        "contract_type": contract_type
    }
    conversation_history.append(interaction)
    save_conversation(interaction)

    print("\n🎉 Details collected successfully!")

    # Show conversation history
    print("\n🕑 Conversation History:")
    for i, h in enumerate(conversation_history, 1):
        print(f"\nInteraction #{i}")
        print(f"❓ Question: {h['question']}")
        print(f"✅ Answer: {h['answer']}")
        if h["referenced_articles"]:
            print(f"📘 Referenced Articles: {', '.join(h['referenced_articles'])}")
        if h["structured_info"]["details"]:
            print(f"📋 Contract Details:")
            print(f"{'Field':<30} | {'Value':<50}")
            print("-" * 80)
            for field, value in h["structured_info"]["details"].items():
                print(f"{field.replace('_', ' '):<30} | {value:<50}")

    # Additional questions loop
    while True:
        additional_query = input("\nDo you have any questions about Tunisian Labour Code? (yes/no): ").strip().lower()
        if additional_query != "yes":
            break
        user_input = input("\nAsk your question: ").strip()
        if not validate_query(user_input):
            continue

        print("\n🔍 Searching relevant articles...")
        result = chatbot.invoke({
            "query": user_input,
            "context": "",
            "answer": "",
            "structured_info": {"articles": [], "details": details},
            "details_collected": True,
            "contract_type": contract_type
        })

        print("\n=== Answer ===")
        print(result["answer"])

        # Extract articles mentioned in context
        articles_mentioned = re.findall(r'\[Article (\d+(?:_\d+)?)\]', result["context"])
        unique_articles = list(set(articles_mentioned))

        if unique_articles:
            print(f"\n📋 Referenced articles: {', '.join(unique_articles)}")

        interaction = {
            "question": user_input,
            "answer": result["answer"],
            "structured_info": result["structured_info"],
            "referenced_articles": unique_articles,
            "contract_type": contract_type
        }
        conversation_history.append(interaction)
        save_conversation(interaction)

        feedback = input("\nIs this information sufficient? (yes/no): ").strip().lower()
        if feedback == "no":
            print("💡 Please provide more details or ask another question.")

    print("\n🎉 System ready for contract generation!")
    print(f"📄 Details for {contract_type} collected. You can now generate your contract using your preferred system.")

if __name__ == "__main__":
    run_chatbot()
