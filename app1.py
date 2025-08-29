import streamlit as st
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
from typing import TypedDict
from retry import retry
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_RIGHT, TA_CENTER
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import arabic_reshaper
from bidi.algorithm import get_display
import io
import uuid
from datetime import datetime
import hashlib
import smtplib
from email.mime.text import MIMEText
import random
import string


# Page Configuration
st.set_page_config(
    page_title="Tunisian Contract Generator",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Setup Logging
logging.basicConfig(filename="app.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

from dataclasses import dataclass

# Configuration
@dataclass
class Config:
    smtp_server: str = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    smtp_port: int = int(os.getenv("SMTP_PORT", "587"))
    email_address: str = os.getenv("EMAIL_ADDRESS", "your.email@gmail.com")
    email_password: str = os.getenv("EMAIL_PASSWORD", "your-email-password")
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
        You are a legal assistant specialized in Tunisian Labour Code.
        Answer questions using provided context, citing articles as "Article X".
        Focus on legal queries only.
        """).strip()

config = Config()

# Language Dictionary
LANGUAGES = {
    "1": {  # Arabic
        "name": "Arabic",
        "folder": "template",
        "display_name": "العربية",
        "placeholder_prefix": "إدراج",
        "greeting": "مرحباً",
        "login_title": "منشئ العقود التونسية - تسجيل الدخول",
        "login_instruction": "الرجاء تسجيل الدخول أو إنشاء حساب للوصول إلى منشئ العقود",
        "username": "اسم المستخدم",
        "password": "كلمة المرور",
        "create_account": "إنشاء حساب",
        "forgot_password": "نسيت كلمة المرور؟",
        "reset_password": "إعادة تعيين كلمة المرور",
        "send_code": "إرسال الرمز",
        "reset_code": "رمز إعادة التعيين",
        "new_password": "كلمة المرور الجديدة",
        "confirm_new_password": "تأكيد كلمة المرور الجديدة",
        "reset_button": "إعادة التعيين",
        "email": "البريد الإلكتروني",
        "login_button": "تسجيل الدخول",
        "account_created": "تم إنشاء الحساب بنجاح! يرجى تسجيل الدخول.",
        "password_mismatch": "كلمات المرور غير متطابقة",
        "invalid_credentials": "اسم المستخدم أو كلمة المرور غير صحيحة",
        "reset_success": "تم إرسال رمز إعادة التعيين!",
        "reset_failed": "فشل إرسال رمز إعادة التعيين",
        "password_changed": "تم تغيير كلمة المرور بنجاح!",
        "invalid_code": "رمز إعادة التعيين غير صالح",
        "user_not_found": "المستخدم غير موجود",
        "contract_details": "تفاصيل العقد",
        "ask_legal": "اسأل عن قانون العمل التونسي",
        "generate_contract": "إنشاء العقد",
        "preview": "معاينة العقد",
        "history": "سجل المحادثات",
        "logout": "تسجيل الخروج"
    },
    "2": {  # English
        "name": "English",
        "folder": "template_AN",
        "display_name": "English",
        "placeholder_prefix": "Insert",
        "greeting": "Welcome",
        "login_title": "Tunisian Contract Generator - Login",
        "login_instruction": "Please log in or create an account to access the contract generator",
        "username": "Username",
        "password": "Password",
        "create_account": "Create Account",
        "forgot_password": "Forgot Password?",
        "reset_password": "Reset Password",
        "send_code": "Send Code",
        "reset_code": "Reset Code",
        "new_password": "New Password",
        "confirm_new_password": "Confirm New Password",
        "reset_button": "Reset",
        "email": "Email",
        "login_button": "Login",
        "account_created": "Account created successfully! Please log in.",
        "password_mismatch": "Passwords do not match",
        "invalid_credentials": "Invalid username or password",
        "reset_success": "Reset code sent!",
        "reset_failed": "Failed to send reset code",
        "password_changed": "Password changed successfully!",
        "invalid_code": "Invalid reset code",
        "user_not_found": "User not found",
        "contract_details": "Contract Details",
        "ask_legal": "Ask about Tunisian Labour Code",
        "generate_contract": "Generate Contract",
        "preview": "Contract Preview",
        "history": "Conversation History",
        "logout": "Logout"
    },
    "3": {  # French
        "name": "French",
        "folder": "template_FR",
        "display_name": "Français",
        "placeholder_prefix": "Insérer",
        "greeting": "Bienvenue",
        "login_title": "Générateur de Contrats Tunisien - Connexion",
        "login_instruction": "Veuillez vous connecter ou créer un compte pour accéder au générateur de contrats",
        "username": "Nom d'utilisateur",
        "password": "Mot de passe",
        "create_account": "Créer un compte",
        "forgot_password": "Mot de passe oublié?",
        "reset_password": "Réinitialiser le mot de passe",
        "send_code": "Envoyer le code",
        "reset_code": "Code de réinitialisation",
        "new_password": "Nouveau mot de passe",
        "confirm_new_password": "Confirmer le nouveau mot de passe",
        "reset_button": "Réinitialiser",
        "email": "Email",
        "login_button": "Connexion",
        "account_created": "Compte créé avec succès! Veuillez vous connecter.",
        "password_mismatch": "Les mots de passe ne correspondent pas",
        "invalid_credentials": "Nom d'utilisateur ou mot de passe incorrect",
        "reset_success": "Code de réinitialisation envoyé!",
        "reset_failed": "Échec de l'envoi du code de réinitialisation",
        "password_changed": "Mot de passe changé avec succès!",
        "invalid_code": "Code de réinitialisation invalide",
        "user_not_found": "Utilisateur non trouvé",
        "contract_details": "Détails du contrat",
        "ask_legal": "Posez une question sur le Code du travail tunisien",
        "generate_contract": "Générer le contrat",
        "preview": "Aperçu du contrat",
        "history": "Historique des conversations",
        "logout": "Déconnexion"
    }
}

# Contract Types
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

# Register Fonts
try:
    pdfmetrics.registerFont(TTFont('Amiri', 'TUN_NV/fonts/Amiri-1.003/Amiri-1.003/Amiri-Regular.ttf'))
    pdfmetrics.registerFont(TTFont('Amiri-Bold', 'TUN_NV/fonts/Amiri-1.003/Amiri-1.003/Amiri-Bold.ttf'))
except Exception as e:
    st.error(f"Failed to load Amiri fonts: {e}. Ensure font files are in TUN_NV/fonts/")
    st.stop()

# Initialize Components
load_dotenv()

@retry(tries=3, delay=2, backoff=2)
def initialize_chromadb():
    client = chromadb.PersistentClient(path=config.chroma_dir)
    return client.get_collection(name=config.collection_name)

@retry(tries=3, delay=2, backoff=2)
def initialize_embedding_model():
    return SentenceTransformer(config.embedding_model_name)

@retry(tries=3, delay=2, backoff=2)
def initialize_titan_llm():
    return ChatBedrock(
        model_id=config.titan_model_id,
        model_kwargs={"temperature": config.temperature, "maxTokenCount": config.max_tokens, "topP": config.top_p},
        region_name=config.aws_region
    )

class ChromaRetriever:
    def __init__(self, collection, embedding_model, k=5):
        self.collection = collection
        self.embedding_model = embedding_model
        self.k = k
    
    def get_relevant_documents(self, query: str) -> list[Document]:
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()
            results = self.collection.query(query_embeddings=query_embedding, n_results=self.k, include=["documents", "metadatas"])
            return [Document(page_content=doc, metadata=meta) for doc, meta in zip(results['documents'][0], results['metadatas'][0])]
        except Exception as e:
            logging.error(f"Error retrieving documents: {e}")
            return []

class AgentState(TypedDict):
    query: str
    context: str
    answer: str
    details: dict
    contract_type: str
    language: str

def retrieve_node(state: AgentState) -> AgentState:
    docs = st.session_state.retriever.get_relevant_documents(state['query'])
    context = "\n\n".join(f"[Article {doc.metadata.get('article', 'N/A')}] {doc.page_content}" for doc in docs)
    return {**state, "context": context}

def generate_node(state: AgentState) -> AgentState:
    full_prompt = f"{config.system_prompt}\n\nContext:\n{state['context']}\n\nQuestion: {state['query']}"
    response = st.session_state.llm.invoke([HumanMessage(content=full_prompt)])
    return {**state, "answer": response.content}

def init_chatbot():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    return graph.compile()

def read_template(template_path: str, language: str) -> list:
    if not os.path.exists(template_path):
        st.error(f"Template file not found: {template_path}")
        logging.error(f"Template file not found: {template_path}")
        return []
    try:
        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()
        placeholder_pattern = rf'\[{LANGUAGES[language]["placeholder_prefix"]} ([^\]]+)\]'
        placeholders = re.findall(placeholder_pattern, template)
        seen = {}
        unique_placeholders = []
        for p in placeholders:
            field = p.replace(" ", "_")
            if field not in seen:
                seen[field] = 1
                unique_placeholders.append(field)
            else:
                seen[field] += 1
                unique_placeholders.append(f"{field}_{seen[field]}")
        return unique_placeholders
    except Exception as e:
        st.error(f"Error reading template at {template_path}: {e}")
        logging.error(f"Error reading template at {template_path}: {e}")
        return []

def generate_prompts(fields: list, language: str) -> dict:
    prompts = {}
    for field in fields:
        display_field = re.sub(r'_\d+$', '', field.replace('_', ' '))
        prompts[field] = f"{LANGUAGES[language]['placeholder_prefix']} {display_field}: "
    return prompts

def shape_arabic(text: str) -> str:
    if not any('\u0600' <= c <= '\u06FF' for c in text):
        return text
    reshaper = arabic_reshaper.ArabicReshaper(configuration={'use_unshaped_instead_of_isolated': True})
    return get_display(reshaper.reshape(text))

def fill_template(template: str, details: dict, language: str) -> str:
    filled = template
    for field, value in details.items():
        if field in ["contract_type", "language", "template_path"]:
            continue
        display_field = re.sub(r'_\d+$', '', field.replace('_', ' '))
        placeholder = f"[{LANGUAGES[language]['placeholder_prefix']} {display_field}]"
        filled = filled.replace(placeholder, str(value))
    return filled

def generate_pdf_in_memory(details: dict, contract_ref: str, language: str) -> bytes:
    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=inch, leftMargin=inch, topMargin=inch, bottomMargin=inch)
    styles = getSampleStyleSheet()
    style = ParagraphStyle('ArabicBody', parent=styles['Normal'], fontName='Amiri', fontSize=12, alignment=TA_RIGHT, leading=18) if language == "1" else styles['Normal']
    title_style = ParagraphStyle('Title', parent=styles['Title'], fontName='Amiri' if language == "1" else 'Helvetica', fontSize=16, alignment=TA_CENTER)
    
    with open(details['template_path'], "r", encoding="utf-8") as f:
        template = f.read()
    content = fill_template(template, details, language).split("\n")
    flowables = [Paragraph(shape_arabic(details['contract_type']) if language == "1" else details['contract_type'], title_style)]
    flowables.append(Spacer(1, 12))
    flowables.extend(Paragraph(shape_arabic(line) if language == "1" else line, style) for line in content if line.strip())
    flowables.append(Spacer(1, 12))
    notice = {
        "1": "تنبيه: يرجى مراجعة العقد من قبل محام مقيم في تونس.",
        "2": "Note: Please have the contract reviewed by a Tunisian lawyer.",
        "3": "Remarque : Veuillez faire examiner le contrat par un avocat tunisien."
    }
    flowables.append(Paragraph(shape_arabic(notice[language]) if language == "1" else notice[language], style))
    
    def add_page_numbers(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.drawString(inch, 0.75 * inch, f"Page {canvas.getPageNumber()}  Ref: {contract_ref}")
    
    doc.build(flowables, onFirstPage=add_page_numbers, onLaterPages=add_page_numbers)
    return output.getvalue()

def generate_reset_code(length: int = 6) -> str:
    """Generate a random numeric reset code of given length."""
    return ''.join(random.choices(string.digits, k=length))

def send_reset_email(email: str, code: str, language: str) -> bool:
    """Send a password reset code to the user's email address."""
    try:
        lang = LANGUAGES[language]
        subject = {
            "1": "رمز إعادة تعيين كلمة المرور",
            "2": "Password Reset Code",
            "3": "Code de réinitialisation du mot de passe"
        }[language]
        body = {
            "1": f"رمز إعادة تعيين كلمة المرور الخاص بك هو: {code}",
            "2": f"Your password reset code is: {code}",
            "3": f"Votre code de réinitialisation du mot de passe est : {code}"
        }[language]
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = subject
        msg["From"] = config.email_address
        msg["To"] = email

        with smtplib.SMTP(config.smtp_server, config.smtp_port) as server:
            server.starttls()
            server.login(config.email_address, config.email_password)
            server.sendmail(config.email_address, [email], msg.as_string())
        return True
    except Exception as e:
        logging.error(f"Failed to send reset email: {e}")
        return False

# Authentication Functions
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def load_users():
    try:
        if os.path.exists("users.json"):
            with open("users.json", "r", encoding="utf-8") as f:
                users = json.load(f)
                # Migrate old format to new format if necessary
                migrated_users = {}
                for username, data in users.items():
                    if isinstance(data, str):
                        # Old format: username -> hashed_password
                        migrated_users[username] = {"password": data, "email": ""}
                    else:
                        # New format: username -> {"password": hashed_password, "email": email}
                        migrated_users[username] = data
                return migrated_users
        return {}
    except Exception as e:
        st.error(f"Error loading users: {e}")
        logging.error(f"Error loading users: {e}")
        return {}

def save_users(users: dict):
    try:
        with open("users.json", "w", encoding="utf-8") as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.error(f"Error saving users: {e}")
        logging.error(f"Error saving users: {e}")

def authenticate(username: str, password: str) -> bool:
    users = load_users()
    if username not in users:
        return False
    user_data = users[username]
    # Handle both old and new user data formats
    hashed_password = user_data.get("password", user_data) if isinstance(user_data, dict) else user_data
    return hashed_password == hash_password(password)

def create_account(username: str, password: str, email: str) -> bool:
    lang = LANGUAGES[st.session_state.language]
    if not username or not password or not email:
        st.error("Username, password, and email are required")
        return False
    users = load_users()
    if username in users:
        st.error("Username already exists")
        return False
    users[username] = {"password": hash_password(password), "email": email}
    save_users(users)
    st.success(lang['account_created'])
    return True

def reset_password(username: str, new_password: str, code: str) -> bool:
    if code != st.session_state.get("reset_code"):
        st.error(LANGUAGES[st.session_state.language]["invalid_code"])
        return False
    users = load_users()
    if username not in users:
        st.error(LANGUAGES[st.session_state.language]["user_not_found"])
        return False
    users[username]["password"] = hash_password(new_password)
    save_users(users)
    return True

# Save Conversation History
def save_conversation(interaction: dict):
    try:
        with open("conversation_log.json", "a", encoding="utf-8") as f:
            json.dump(interaction, f, ensure_ascii=False)
            f.write("\n")
    except Exception as e:
        st.warning(f"Failed to save conversation: {e}")
        logging.warning(f"Failed to save conversation: {e}")

# Professional CSS Theme
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Root Variables */
    :root {
        --primary-blue: #1E3A8A;
        --secondary-blue: #3B82F6;
        --light-blue: #DBEAFE;
        --accent-blue: #60A5FA;
        --pure-white: #FFFFFF;
        --light-gray: #F8FAFC;
        --medium-gray: #64748B;
        --dark-gray: #1E293B;
        --border-color: #E2E8F0;
        --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.05);
        --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1);
        --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1);
        --border-radius: 8px;
        --border-radius-lg: 12px;
    }
    
    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, var(--light-gray) 0%, var(--pure-white) 100%);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Hide Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Custom Header */
    .main-header {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
        padding: 2rem 3rem;
        margin: -1rem -1rem 2rem -1rem;
        color: var(--pure-white);
        border-radius: 0 0 var(--border-radius-lg) var(--border-radius-lg);
        box-shadow: var(--shadow-lg);
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: url('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><pattern id="grid" width="10" height="10" patternUnits="userSpaceOnUse"><path d="M 10 0 L 0 0 0 10" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="0.5"/></pattern></defs><rect width="100" height="100" fill="url(%23grid)"/></svg>');
        opacity: 0.3;
    }
    
    .header-content {
        position: relative;
        z-index: 2;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    .logo-section {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    
    .logo-img {
    width: 60px;
    height: 60px;
    object-fit: contain; /* Ensures the image scales properly */
}
    
    .header-title {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
        letter-spacing: -0.025em;
    }
    
    .header-subtitle {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
        font-weight: 400;
    }
    
    .user-info {
        text-align: right;
        background: rgba(255, 255, 255, 0.1);
        padding: 1rem 1.5rem;
        border-radius: var(--border-radius);
        backdrop-filter: blur(10px);
    }
    
    .welcome-text {
        font-size: 1.1rem;
        font-weight: 500;
        margin: 0;
    }
    
    .username {
        font-size: 0.9rem;
        opacity: 0.8;
        margin: 0.25rem 0 0 0;
    }
    
    /* Card Styles */
    .custom-card {
        background: var(--pure-white);
        border: 1px solid var(--border-color);
        border-radius: var(--border-radius-lg);
        padding: 2rem;
        margin: 1.5rem 0;
        box-shadow: var(--shadow-md);
        transition: all 0.3s ease;
    }
    
    .custom-card:hover {
        box-shadow: var(--shadow-lg);
        transform: translateY(-2px);
    }
    
    .card-title {
        color: var(--primary-blue);
        font-size: 1.5rem;
        font-weight: 600;
        margin: 0 0 1rem 0;
        border-bottom: 2px solid var(--light-blue);
        padding-bottom: 0.75rem;
    }
    
    /* Button Styles */
    .stButton > button {
        background: linear-gradient(135deg, var(--secondary-blue) 0%, var(--primary-blue) 100%);
        color: var(--pure-white);
        border: none;
        border-radius: var(--border-radius);
        padding: 0.75rem 2rem;
        font-weight: 500;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: var(--shadow-sm);
        width: 100%;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
        box-shadow: var(--shadow-md);
        transform: translateY(-1px);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* Secondary Button */
    .secondary-button > button {
        background: var(--pure-white);
        color: var(--secondary-blue);
        border: 2px solid var(--secondary-blue);
    }
    
    .secondary-button > button:hover {
        background: var(--light-blue);
    }
    
    /* Input Styles */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stTextArea > div > div > textarea {
        border: 2px solid var(--border-color);
        border-radius: var(--border-radius);
        padding: 0.75rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        background: var(--pure-white);
    }
    
    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: var(--secondary-blue);
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
        outline: none;
    }
    
    /* Sidebar Styles */
    .css-1d391kg {
        background: var(--pure-white);
        border-right: 1px solid var(--border-color);
    }
    
    .sidebar-header {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
        color: var(--pure-white);
        padding: 1.5rem;
        margin: -1rem -1rem 1rem -1rem;
        border-radius: 0 0 var(--border-radius) var(--border-radius);
    }
    
    /* Login Page Styles */
    .login-container {
        max-width: 400px;
        margin: 2rem auto;
        background: var(--pure-white);
        border-radius: var(--border-radius-lg);
        box-shadow: var(--shadow-lg);
        overflow: hidden;
    }
    
    .login-header {
        background: linear-gradient(135deg, var(--primary-blue) 0%, var(--secondary-blue) 100%);
        padding: 2rem;
        text-align: center;
        color: var(--pure-white);
    }
    
    .login-body {
        padding: 2rem;
    }
    
    .login-logo {
        width: 80px;
        height: 80px;
        margin: 0 auto 1rem auto;
        display: block;
        filter: brightness(0) invert(1);
    }
    
    /* Success/Error Messages */
    .stSuccess {
        background: linear-gradient(135deg, #D1FAE5 0%, #A7F3D0 100%);
        color: #065F46;
        border: 1px solid #34D399;
        border-radius: var(--border-radius);
        padding: 1rem;
    }
    
    .stError {
        background: linear-gradient(135deg, #FEE2E2 0%, #FECACA 100%);
        color: #991B1B;
        border: 1px solid #F87171;
        border-radius: var(--border-radius);
        padding: 1rem;
    }
    
    /* Tab Styles */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: var(--light-gray);
        color: var(--medium-gray);
        border-radius: var(--border-radius);
        padding: 0.75rem 1.5rem;
        border: 1px solid var(--border-color);
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--secondary-blue);
        color: var(--pure-white);
        border-color: var(--secondary-blue);
    }
    
    /* Form Styles */
    .stForm {
        background: var(--light-gray);
        padding: 2rem;
        border-radius: var(--border-radius-lg);
        border: 1px solid var(--border-color);
    }
    
    /* Expander Styles */
    .streamlit-expanderHeader {
        background: var(--light-blue);
        color: var(--primary-blue);
        border-radius: var(--border-radius);
        font-weight: 500;
    }
    
    /* Progress Indicator */
    .progress-container {
        display: flex;
        align-items: center;
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .progress-step {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        font-size: 0.9rem;
    }
    
    .progress-step.active {
        background: var(--secondary-blue);
        color: var(--pure-white);
    }
    
    .progress-step.completed {
        background: #10B981;
        color: var(--pure-white);
    }
    
    .progress-step.pending {
        background: var(--border-color);
        color: var(--medium-gray);
    }
    
    .progress-line {
        flex: 1;
        height: 2px;
        background: var(--border-color);
    }
    
    .progress-line.completed {
        background: #10B981;
    }
    
    /* Language Selector */
    .language-selector {
        position: absolute;
        top: 1rem;
        right: 1rem;
        background: rgba(255, 255, 255, 0.1);
        border-radius: var(--border-radius);
        backdrop-filter: blur(10px);
    }
    
    /* Statistics Cards */
    .stat-card {
        background: var(--pure-white);
        border-radius: var(--border-radius-lg);
        padding: 1.5rem;
        text-align: center;
        box-shadow: var(--shadow-md);
        border: 1px solid var(--border-color);
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--primary-blue);
        margin: 0;
    }
    
    .stat-label {
        font-size: 0.9rem;
        color: var(--medium-gray);
        margin: 0.5rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Mobile Responsiveness */
    @media (max-width: 768px) {
        .main-header {
            padding: 1.5rem 1rem;
            margin: -1rem -1rem 1rem -1rem;
        }
        
        .header-content {
            flex-direction: column;
            gap: 1rem;
            text-align: center;
        }
        
        .header-title {
            font-size: 2rem;
        }
        
        .custom-card {
            padding: 1.5rem;
            margin: 1rem 0;
        }
        
        .login-container {
            margin: 1rem;
            max-width: none;
        }
    }
    
    /* Animation Classes */
    .fade-in {
        animation: fadeIn 0.6s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .slide-in-right {
        animation: slideInRight 0.6s ease-out;
    }
    
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(30px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    /* Tunisian Flag Colors Accent */
    .tunisia-accent {
        border-left: 4px solid #E31837;
        padding-left: 1rem;
    }
    
    .tunisia-badge {
        background: linear-gradient(45deg, #E31837, #E31837);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Session State
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'language' not in st.session_state:
    st.session_state.language = "2"  # Default to English
if 'reset_stage' not in st.session_state:
    st.session_state.reset_stage = None
if 'reset_username' not in st.session_state:
    st.session_state.reset_username = None
if 'reset_code' not in st.session_state:
    st.session_state.reset_code = None
if 'details' not in st.session_state:
    st.session_state.details = {}
if 'contract_type' not in st.session_state:
    st.session_state.contract_type = None
if 'template_path' not in st.session_state:
    st.session_state.template_path = None
if 'placeholders' not in st.session_state:
    st.session_state.placeholders = []
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []
if 'chatbot' not in st.session_state:
    try:
        st.session_state.retriever = ChromaRetriever(initialize_chromadb(), initialize_embedding_model(), k=config.top_k_results)
        st.session_state.llm = initialize_titan_llm()
        st.session_state.chatbot = init_chatbot()
    except Exception as e:
        st.error(f"Failed to initialize chatbot components: {e}")
        st.stop()

# Custom Components
def render_progress_indicator(current_step: int, steps: list):
    """Render a progress indicator"""
    progress_html = '<div class="progress-container">'
    
    for i, step in enumerate(steps):
        step_class = "completed" if i < current_step else "active" if i == current_step else "pending"
        progress_html += f'<div class="progress-step {step_class}">{i + 1}</div>'
        
        if i < len(steps) - 1:
            line_class = "completed" if i < current_step else ""
            progress_html += f'<div class="progress-line {line_class}"></div>'
    
    progress_html += '</div>'
    st.markdown(progress_html, unsafe_allow_html=True)

def render_stat_card(number: str, label: str):
    """Render a statistics card"""
    return f"""
    <div class="stat-card fade-in">
        <div class="stat-number">{number}</div>
        <div class="stat-label">{label}</div>
    </div>
    """

# Authentication Interface
if not st.session_state.authenticated:
    lang = LANGUAGES[st.session_state.language]
    
    # Language selector in top right
    col1, col2 = st.columns([3, 1])
    with col2:
        selected_language = st.selectbox(
           "Select Language",  # Provide a meaningful label
            options=list(LANGUAGES.keys()),
            format_func=lambda k: f"🌐 {LANGUAGES[k]['display_name']}",
            key="auth_language_selector",
            label_visibility="collapsed"  # Keep the label hidden visually
)
    st.session_state.language = selected_language
    
    # Login container
    st.markdown("""
    <div class="login-container fade-in">
        <div class="login-header">
            <img src="data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTAwIiBoZWlnaHQ9IjEwMCIgdmlld0JveD0iMCAwIDEwMCAxMDAiIGZpbGw9Im5vbmUiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+CjxyZWN0IHdpZHRoPSIxMDAiIGhlaWdodD0iMTAwIiByeD0iMjAiIGZpbGw9IiMxRTNBOEEiLz4KPHN2ZyB3aWR0aD0iNjAiIGhlaWdodD0iNjAiIHZpZXdCb3g9IjAgMCA2MCA2MCIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4PSIyMCIgeT0iMjAiPgo8cGF0aCBkPSJNMTUgNDBMMzAgMjBMMzAgNDBMMTUgNDBaTTQ1IDIwTDQ1IDQwTDMwIDQwTDMwIDIwTDQ1IDIwWiIgZmlsbD0id2hpdGUiLz4KPHN2Zz4KPC9zdmc+" class="login-logo" alt="Logo">
            <h1 style="margin: 1rem 0 0 0; font-size: 1.8rem;">""" + lang['login_title'] + """</h1>
            <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">""" + lang['login_instruction'] + """</p>
        </div>
        <div class="login-body">
    """, unsafe_allow_html=True)
    
    # Password reset flow
    if st.session_state.reset_stage == "request_email":
        st.markdown('<div class="card-title">🔐 ' + lang['reset_password'] + '</div>', unsafe_allow_html=True)
        with st.form("reset_request_form"):
            email = st.text_input(lang['email'], key="reset_email_input", placeholder="your.email@example.com")
            submitted = st.form_submit_button(lang['send_code'])
            if submitted:
                users = load_users()
                email_exists = any(user_data.get("email") == email for user_data in users.values())
                if email_exists:
                    st.session_state.reset_code = generate_reset_code()
                    st.session_state.reset_username = next(username for username, data in users.items() if data.get("email") == email)
                    if send_reset_email(email, st.session_state.reset_code, st.session_state.language):
                        st.session_state.reset_stage = "enter_code"
                        st.success("✅ " + lang['reset_success'])
                    else:
                        st.error("❌ " + lang['reset_failed'])
                else:
                    st.error("❌ " + lang['user_not_found'])
    
    elif st.session_state.reset_stage == "enter_code":
        st.markdown('<div class="card-title">🔑 ' + lang['reset_password'] + '</div>', unsafe_allow_html=True)
        with st.form("reset_code_form"):
            code = st.text_input(lang['reset_code'], key="reset_code_input", max_chars=6, placeholder="123456")
            new_pass = st.text_input(lang['new_password'], type="password", key="new_pass_input")
            confirm_pass = st.text_input(lang['confirm_new_password'], type="password", key="confirm_pass_input")
            submitted = st.form_submit_button(lang['reset_button'])
            if submitted:
                if new_pass != confirm_pass:
                    st.error("❌ " + lang['password_mismatch'])
                elif reset_password(st.session_state.reset_username, new_pass, code):
                    st.success("✅ " + lang['password_changed'])
                    st.session_state.reset_stage = None
                    st.session_state.reset_username = None
                    st.session_state.reset_code = None
                    st.rerun()
    
    else:
        tab1, tab2 = st.tabs(["🔐 " + lang['login_button'], "👤 " + lang['create_account']])
        
        with tab1:
            with st.form("login_form"):
                username = st.text_input(lang['username'], key="login_username", placeholder="Enter your username")
                password = st.text_input(lang['password'], type="password", key="login_password", placeholder="Enter your password")
                col1, col2 = st.columns(2)
                with col1:
                    submit_button = st.form_submit_button(lang['login_button'])
                with col2:
                    forgot_button = st.form_submit_button("🔑 " + lang['forgot_password'])
                
                if submit_button:
                    if authenticate(username, password):
                        st.session_state.authenticated = True
                        st.session_state.username = username
                        st.success("✅ Welcome back!")
                        st.rerun()
                    else:
                        st.error("❌ " + lang['invalid_credentials'])
                
                if forgot_button:
                    st.session_state.reset_stage = "request_email"
                    st.rerun()
        
        with tab2:
            with st.form("signup_form"):
                new_username = st.text_input(lang['username'], key="signup_username", placeholder="Choose a username")
                new_email = st.text_input(lang['email'], key="signup_email", placeholder="your.email@example.com")
                new_password = st.text_input(lang['password'], type="password", key="signup_password", placeholder="Choose a strong password")
                confirm_password = st.text_input(lang['confirm_new_password'], type="password", key="confirm_password", placeholder="Confirm your password")
                if st.form_submit_button("✨ " + lang['create_account']):
                    if new_password != confirm_password:
                        st.error("❌ " + lang['password_mismatch'])
                    elif create_account(new_username, new_password, new_email):
                        st.rerun()
    
    st.markdown("</div></div>", unsafe_allow_html=True)

else:
    
    # Main Interface
    lang = LANGUAGES[st.session_state.language]
    
    # Header
    st.markdown(f"""
<div class="main-header">
    <div class="header-content">
        <div class="logo-section">
            <img src="image/e_tafakna_logo.png" class="logo-img" alt="Tafakna Tunisian Contract Generator Logo">  <!-- Updated to .png -->
            <div>
                <h1 class="header-title">Tunisian Contract Generator</h1>
                <p class="header-subtitle">🇹🇳 Professional Legal Document Creator</p>
            </div>
        </div>
        <div class="user-info">
            <p class="welcome-text">{lang['greeting']}</p>
            <p class="username">👤 {st.session_state.username}</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
    
    # Progress indicator
    current_step = 0
    if st.session_state.language and st.session_state.contract_type:
        current_step = 1
    if st.session_state.placeholders:
        current_step = 2
    if st.session_state.details:
        current_step = 3
    
    render_progress_indicator(current_step, ["Language & Type", "Details", "Generate", "Complete"])
    
    # Main content in cards
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Language and Contract Selection Card
        st.markdown('<div class="custom-card fade-in">', unsafe_allow_html=True)
        st.markdown(f'<div class="card-title">🌍 {lang["contract_details"]}</div>', unsafe_allow_html=True)
        
        subcol1, subcol2 = st.columns(2)
        with subcol1:
            language = st.selectbox(
                "🌐 Language / اللغة / Langue",
                options=list(LANGUAGES.keys()),
                format_func=lambda k: LANGUAGES[k]['display_name'],
                key="main_language_select",
                index=int(st.session_state.language)-1
            )
        
        if language != st.session_state.language:
            st.session_state.language = language
            st.session_state.details = {}
            st.session_state.contract_type = None
            st.session_state.template_path = None
            st.session_state.placeholders = []
            st.rerun()
        
        with subcol2:
            contracts = CONTRACT_TYPES[LANGUAGES[st.session_state.language]["name"]]
            contract_choice = st.selectbox(
                "📄 Contract Type",
                options=list(contracts.keys()),
                format_func=lambda k: contracts[k]['name'],
                key="contract_select",
                label_visibility="visible"
            )
            
            if contract_choice:
                st.session_state.contract_type = contracts[contract_choice]["name"]
                st.session_state.template_path = os.path.join(
                    LANGUAGES[st.session_state.language]["folder"],
                    contracts[contract_choice]["template"]
                )
                st.session_state.placeholders = read_template(st.session_state.template_path, st.session_state.language)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Contract Details Form
        if st.session_state.placeholders:
            st.markdown('<div class="custom-card slide-in-right">', unsafe_allow_html=True)
            st.markdown(f'<div class="card-title">📝 {lang["contract_details"]}</div>', unsafe_allow_html=True)
            
            with st.form(key="details_form"):
                prompts = generate_prompts(st.session_state.placeholders, st.session_state.language)
                cols = st.columns(2)
                for i, field in enumerate(st.session_state.placeholders):
                    with cols[i % 2]:
                        st.session_state.details[field] = st.text_input(
                            prompts[field],
                            key=f"input_{field}",
                            placeholder=f"Enter {field.replace('_', ' ')}"
                        )
                
                if st.form_submit_button("🚀 " + lang['generate_contract']):
                    missing_fields = [field for field in st.session_state.placeholders if not st.session_state.details[field]]
                    if missing_fields:
                        missing_field_names = [re.sub(r'_\d+$', '', f.replace('_', ' ')) for f in missing_fields]
                        st.error(f"❌ Please fill in: {', '.join(missing_field_names)}")
                    else:
                        st.session_state.details.update({
                            "contract_type": st.session_state.contract_type,
                            "language": st.session_state.language,
                            "template_path": st.session_state.template_path
                        })
                        st.success("✅ Details saved successfully!")
                        
                        with open(st.session_state.template_path, "r", encoding="utf-8") as f:
                            template = f.read()
                        preview = fill_template(template, st.session_state.details, st.session_state.language)
                        
                        # Preview in expander
                        with st.expander("👀 " + lang['preview'], expanded=True):
                            st.text_area("", preview, height=300, disabled=True, key="preview_area")
            
            st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        # Statistics Cards
        st.markdown(render_stat_card(str(len(st.session_state.conversation_history)), "Questions Asked"), unsafe_allow_html=True)
        st.markdown(render_stat_card("8", "Contract Types"), unsafe_allow_html=True)
        st.markdown(render_stat_card("3", "Languages"), unsafe_allow_html=True)
        
        # Quick Actions Card
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">⚡ Quick Actions</div>', unsafe_allow_html=True)
        
        if st.session_state.details:
            if st.button("📄 Generate PDF", key="generate_pdf_button"):
                with st.spinner("Generating your contract..."):
                    contract_ref = f"CON-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
                    try:
                        pdf_bytes = generate_pdf_in_memory(st.session_state.details, contract_ref, st.session_state.language)
                        st.download_button(
                            label="⬇️ Download Contract PDF",
                            data=pdf_bytes,
                            file_name=f"contract_{contract_ref}.pdf",
                            mime="application/pdf",
                            key="download_pdf"
                        )
                        st.success("✅ Contract generated successfully!")
                    except Exception as e:
                        st.error(f"❌ Failed to generate PDF: {e}")
                        logging.error(f"Failed to generate PDF: {e}")
        
        if st.button("🗂️ " + lang['history'], key="view_history"):
            st.session_state.show_history = not st.session_state.get('show_history', False)
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Legal Questions Section
    if st.session_state.details:
        st.markdown('<div class="custom-card tunisia-accent">', unsafe_allow_html=True)
        st.markdown(f'<div class="card-title">⚖️ {lang["ask_legal"]} <span class="tunisia-badge">AI Powered</span></div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([4, 1])
        with col1:
            query = st.text_input(
               "Ask a Legal Question",  # Provide a meaningful label
                placeholder="Ask about Tunisian labor law...",
                key="query_input",
                label_visibility="collapsed"  # Keep the label hidden visually
)
        with col2:
            ask_button = st.button("🔍 Ask", key="ask_button")
        
        if ask_button and query:
            with st.spinner("🤔 Analyzing your question..."):
                result = st.session_state.chatbot.invoke({
                    "query": query,
                    "context": "",
                    "answer": "",
                    "details": st.session_state.details,
                    "contract_type": st.session_state.contract_type,
                    "language": st.session_state.language
                })
                
                st.markdown("### 💬 Answer")
                st.write(result["answer"])
                
                articles = re.findall(r'\[Article (\d+(?:_\d+)?)\]', result["context"])
                if articles:
                    st.info(f"📚 **Referenced Articles:** {', '.join(set(articles))}")
                
                interaction = {
                    "question": query,
                    "answer": result["answer"],
                    "articles": list(set(articles)),
                    "timestamp": datetime.now().isoformat(),
                    "contract_type": st.session_state.contract_type,
                    "language": LANGUAGES[st.session_state.language]["name"],
                    "username": st.session_state.username
                }
                st.session_state.conversation_history.append(interaction)
                save_conversation(interaction)

    # Conversation History
    if st.session_state.conversation_history:
        st.subheader(lang['history'])
        for i, interaction in enumerate(st.session_state.conversation_history):
            timestamp = datetime.fromisoformat(interaction['timestamp']).strftime("%Y-%m-%d %H:%M:%S")
            with st.expander(f"Question {i+1}: {interaction['question']}"):
                st.write(f"**Answer:** {interaction['answer']}")
                if interaction['articles']:
                    st.write(f"**Articles:** {', '.join(interaction['articles'])}")
                st.write(f"**Time:** {timestamp}")
        
        history_json = json.dumps(st.session_state.conversation_history, ensure_ascii=False, indent=2)
        st.download_button(
            label="Download Conversation History",
            data=history_json,
            file_name="conversation_history.json",
            mime="application/json",
            key="download_history"
        )

    # Generate Contract
    if st.session_state.details:
        if st.button(lang['generate_contract'], key="generate_button"):
            with st.spinner("Generating your contract..."):
                contract_ref = f"CON-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
                try:
                    pdf_bytes = generate_pdf_in_memory(st.session_state.details, contract_ref, st.session_state.language)
                    st.download_button(
                        label="Download Contract PDF",
                        data=pdf_bytes,
                        file_name=f"contract_{contract_ref}.pdf",
                        mime="application/pdf",
                        key="download_pdf"
                    )
                    st.success("Contract generated successfully!")
                except Exception as e:
                    st.error(f"Failed to generate PDF: {e}")
                    logging.error(f"Failed to generate PDF: {e}")

    # Sidebar with Logout and Email Update
with st.sidebar:
    st.header("Settings")
    # Email update form
    with st.form("update_email_form"):
        new_email = st.text_input(lang['email'], key="update_email")
        if st.form_submit_button("Update Email"):
            users = load_users()
            if st.session_state.username in users:
                users[st.session_state.username]["email"] = new_email
                save_users(users)
                st.success("Email updated successfully!")
            else:
                st.error(lang['user_not_found'])
    if st.button(lang['logout'], key="logout_button"):
        st.session_state.authenticated = False
        st.session_state.username = None
        st.session_state.details = {}
        st.session_state.language = "2"
        st.session_state.contract_type = None
        st.session_state.template_path = None
        st.session_state.placeholders = []
        st.session_state.conversation_history = []
        st.session_state.reset_stage = None
        st.session_state.reset_username = None
        st.session_state.reset_code = None
        st.rerun()