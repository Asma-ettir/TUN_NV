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

# === Language and Contract Types Mapping ===
LANGUAGES = {
    "1": {"name": "Arabic", "folder": "template", "display_name": "العربية"},
    "2": {"name": "English", "folder": "template_AN", "display_name": "English"},
    "3": {"name": "French", "folder": "template_FR", "display_name": "Français"}
}

CONTRACT_TYPES = {
    "Arabic": {
        "1": {"name": "عقد شغل محدد المدة", "template": "CDD_AR_mdlxkl_s6a3nf_ogkj9c_krype6_w3asiw_vlgwsh_tu4lqs.txt"},
        "2": {"name": "عقد شغل غير محدد المدة", "template": "CDI_AR_plgb8e_oqtr7w_a5iix4.txt"},
        "3": {"name": "عقد عمل حر", "template": "Freelance_AR_lwskmb_jglzlz_pyn2kf.txt"},
        "4": {"name": "عقد كراء محل تجاري", "template": "Commercial_Lease_AR.txt"},
        "5": {"name": "اتفاقية سرية وعدم إفصاح", "template": "NDA_AR.txt"},
        "6": {"name": "عقد كراء محل سكنى", "template": "Residential_Lease_AR.txt"},
        "7": {"name": "عقد إسداء خدمات", "template": "Service_Contract_AR.txt"},
        "8": {"name": "عقد وعد بيع أصل تجاري", "template": "Promise_Sale_Commercial_AR.txt"}
    },
    "English": {
        "1": {"name": "Fixed-Term Employment Contract", "template": "CDD_EN.txt"},
        "2": {"name": "Indefinite-Term Employment Contract", "template": "CDI_EN.txt"},
        "3": {"name": "Freelance Work Contract", "template": "Freelance_EN.txt"},
        "4": {"name": "Commercial Lease Contract", "template": "Commercial_Lease_EN.txt"},
        "5": {"name": "Non-Disclosure Agreement", "template": "NDA_EN.txt"},
        "6": {"name": "Residential Lease Contract", "template": "Residential_Lease_EN.txt"},
        "7": {"name": "Service Contract", "template": "Service_Contract_EN.txt"},
        "8": {"name": "Promise to Sell Commercial Asset Contract", "template": "Promise_Sale_Commercial_EN.txt"}
    },
    "French": {
        "1": {"name": "Contrat d'Emploi à Durée Déterminée", "template": "CDD_FR.txt"},
        "2": {"name": "Contrat d'Emploi à Durée Indéterminée", "template": "CDI_FR.txt"},
        "3": {"name": "Contrat de Travail Indépendant", "template": "Freelance_FR.txt"},
        "4": {"name": "Contrat de Bail Commercial", "template": "Commercial_Lease_FR.txt"},
        "5": {"name": "Accord de Non-Divulgation", "template": "NDA_FR.txt"},
        "6": {"name": "Contrat de Bail Résidentiel", "template": "Residential_Lease_FR.txt"},
        "7": {"name": "Contrat de Prestation de Services", "template": "Service_Contract_FR.txt"},
        "8": {"name": "Contrat de Promesse de Vente d'Actif Commercial", "template": "Promise_Sale_Commercial_FR.txt"}
    }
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
    language: str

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
        "contract_type": state["contract_type"],
        "language": state["language"]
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
            "contract_type": state["contract_type"],
            "language": state["language"]
        }
    except Exception as e:
        logging.error(f"Error generating response: {e}")
        return {
            "query": query,
            "context": context,
            "structured_info": structured_info,
            "answer": f"Error: {str(e)}",
            "details_collected": state["details_collected"],
            "contract_type": state["contract_type"],
            "language": state["language"]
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
def read_template(template_path: str, language: str) -> list:
    try:
        if not os.path.exists(template_path):
            logging.error(f"Template file {template_path} not found")
            print(f"❌ Template file {template_path} not found.")
            return []

        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()

        print("DEBUG: Template file content preview:")
        print(template[:500])  # Show first 500 chars

        # Match placeholders based on language
        if language == "Arabic":
            placeholder_pattern = r'\[إدراج ([^\]]+)\]'
        elif language == "English":
            placeholder_pattern = r'\[Insert ([^\]]+)\]'
        else:  # French
            placeholder_pattern = r'\[Insérer ([^\]]+)\]'

        placeholders = re.findall(placeholder_pattern, template)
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
def generate_prompts(fields: list, language: str) -> Dict[str, str]:
    prompts = {}
    for field in fields:
        if language == "Arabic":
            prompt_text = f"يرجى تقديم {field.replace('_', ' ')}: "
        elif language == "English":
            prompt_text = f"Please provide the {field.replace('_', ' ')}: "
        else:  # French
            prompt_text = f"Veuillez fournir {field.replace('_', ' ')}: "
        prompts[field] = prompt_text
    return prompts

# === Guided Information Collection ===
def collect_contract_details(template_path: str, contract_type: str, language: str) -> dict:
    details = {"contract_type": contract_type, "language": language}
    placeholders = read_template(template_path, language)
    
    if not placeholders:
        print(f"❌ No valid placeholders found in template {template_path}. Aborting detail collection.")
        return details

    prompts = generate_prompts(placeholders, language)

    print(f"\n=== Mandatory Contract Details Collection ({language}) ===")
    print(f"📝 Please provide all required details for the {contract_type}.")

    for field, prompt in prompts.items():
        while True:
            value = input(prompt).strip()
            if value:
                # Validations
                if any(keyword in field for keyword in ["مبلغ", "Amount", "Montant"]) and not value.replace(".", "").isdigit():
                    print("❌ Amount must be a number (e.g., 1500 or 1500.00).")
                    continue
                if any(keyword in field for keyword in ["تاريخ", "Date", "date"]) and not re.match(r"\d{4}-\d{2}-\d{2}", value):
                    print("❌ Date must be in YYYY-MM-DD format (e.g., 2025-07-01).")
                    continue
                if any(keyword in field for keyword in ["عدد", "Number", "nombre"]) and not value.isdigit():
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
        correction_prompt = (
            "Would you like to correct any field? (yes/no): " if language == "English" else
            "Voulez-vous corriger un champ ? (oui/non) : " if language == "French" else
            "هل ترغب في تصحيح أي حقل؟ (نعم/لا): "
        )
        correction = input(correction_prompt).strip().lower()
        if correction != ("yes" if language == "English" else "oui" if language == "French" else "نعم"):
            break
        available_fields = "\n".join([f"{i+1}. {f.replace('_', ' ')}" for i, f in enumerate(details.keys())])
        correction_field_prompt = (
            f"\nAvailable fields to correct:\n{available_fields}\nEnter the number of the field to correct (or 'cancel'): " if language == "English" else
            f"\nChamps disponibles pour correction :\n{available_fields}\nEntrez le numéro du champ à corriger (ou 'annuler') : " if language == "French" else
            f"\nالحقول المتاحة للتصحيح:\n{available_fields}\nأدخل رقم الحقل لتصحيحه (أو 'إلغاء'): "
        )
        correction = input(correction_field_prompt).strip().lower()
        if correction == ("cancel" if language == "English" else "annuler" if language == "French" else "إلغاء"):
            break
        try:
            field_index = int(correction) - 1
            field_to_correct = list(details.keys())[field_index]
            prompt = prompts.get(field_to_correct, f"Please provide the {field_to_correct.replace('_', ' ')}: ")
            while True:
                value = input(prompt).strip()
                if value:
                    if any(keyword in field_to_correct for keyword in ["مبلغ", "Amount", "Montant"]) and not value.replace(".", "").isdigit():
                        print("❌ Amount must be a number (e.g., 1500 or 1500.00).")
                        continue
                    if any(keyword in field_to_correct for keyword in ["تاريخ", "Date", "date"]) and not re.match(r"\d{4}-\d{2}-\d{2}", value):
                        print("❌ Date must be in YYYY-MM-DD format (e.g., 2025-07-01).")
                        continue
                    if any(keyword in field_to_correct for keyword in ["عدد", "Number", "nombre"]) and not value.isdigit():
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

# === Verify Template Files ===
def verify_templates(language: str, contract_types: dict) -> bool:
    folder = LANGUAGES[[k for k, v in LANGUAGES.items() if v["name"] == language][0]]["folder"]
    missing_files = []
    for key, info in contract_types.items():
        template_path = os.path.join(folder, info["template"])
        if not os.path.exists(template_path):
            missing_files.append(f"{info['name']} ({info['template']})")
    if missing_files:
        print(f"❌ The following template files are missing in the {folder} folder:")
        for file in missing_files:
            print(f"  - {file}")
        print("Please ensure all template files exist or update the CONTRACT_TYPES dictionary.")
        return False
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

    # Select language
    print("\nHi, how can I help you today? 😊")
    print("Please select the language:")
    for key, info in LANGUAGES.items():
        print(f"{key}. {info['display_name']}")
    while True:
        language_choice = input("\nEnter the number of the language (1-3): ").strip()
        if language_choice in LANGUAGES:
            language = LANGUAGES[language_choice]["name"]
            folder = LANGUAGES[language_choice]["folder"]
            print(f"\nSelected language: {language}")
            break
        print("❌ Invalid choice. Please enter a number between 1 and 3.")

    # Verify template files for the selected language
    if not verify_templates(language, CONTRACT_TYPES[language]):
        return

    # Select contract type
    print(f"\nPlease select the type of contract you need ({language}):")
    for key, info in CONTRACT_TYPES[language].items():
        print(f"{key}. {info['name']}")
    while True:
        contract_choice = input(f"\nEnter the number of the contract type (1-8): ").strip()
        if contract_choice in CONTRACT_TYPES[language]:
            contract_type = CONTRACT_TYPES[language][contract_choice]["name"]
            template_path = os.path.join(folder, CONTRACT_TYPES[language][contract_choice]["template"])
            print(f"\nSelected: {contract_type}")
            break
        print("❌ Invalid choice. Please enter a number between 1 and 8.")

    # Mandatory contract details collection
    details = collect_contract_details(template_path, contract_type, language)

    interaction = {
        "question": f"Selected language: {language}, contract type: {contract_type}",
        "answer": "Details collected successfully",
        "structured_info": {"articles": [], "details": details},
        "referenced_articles": [],
        "contract_type": contract_type,
        "language": language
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
        additional_query_prompt = (
            "Do you have any questions about Tunisian Labour Code? (yes/no): " if language == "English" else
            "Avez-vous des questions sur le Code du Travail tunisien ? (oui/non) : " if language == "French" else
            "هل لديك أي أسئلة حول مجلة الشغل التونسية؟ (نعم/لا): "
        )
        additional_query = input(f"\n{additional_query_prompt}").strip().lower()
        if additional_query != ("yes" if language == "English" else "oui" if language == "French" else "نعم"):
            break
        ask_prompt = (
            "Ask your question: " if language == "English" else
            "Posez votre question : " if language == "French" else
            "اسأل سؤالك: "
        )
        user_input = input(f"\n{ask_prompt}").strip()
        if not validate_query(user_input):
            continue

        print("\n🔍 Searching relevant articles...")
        result = chatbot.invoke({
            "query": user_input,
            "context": "",
            "answer": "",
            "structured_info": {"articles": [], "details": details},
            "details_collected": True,
            "contract_type": contract_type,
            "language": language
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
            "contract_type": contract_type,
            "language": language
        }
        conversation_history.append(interaction)
        save_conversation(interaction)

        feedback_prompt = (
            "Is this information sufficient? (yes/no): " if language == "English" else
            "Ces informations sont-elles suffisantes ? (oui/non) : " if language == "French" else
            "هل هذه المعلومات كافية؟ (نعم/لا): "
        )
        feedback = input(f"\n{feedback_prompt}").strip().lower()
        if feedback == ("no" if language == "English" else "non" if language == "French" else "لا"):
            print("💡 Please provide more details or ask another question.")

    print("\n🎉 System ready for contract generation!")
    print(f"📄 Details for {contract_type} in {language} collected. You can now generate your contract using your preferred system.")

if __name__ == "__main__":
    run_chatbot()