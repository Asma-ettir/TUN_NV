import json
import os
import logging
import uuid
import re
from datetime import datetime
from typing import Dict, Optional, List, Tuple
from retry import retry

# ReportLab
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Bidi/reshaping
import arabic_reshaper
from bidi.algorithm import get_display

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

pdfmetrics.registerFont(TTFont('Amiri', 'TUN_NV/fonts/Amiri-1.003/Amiri-1.003/Amiri-Regular.ttf'))
pdfmetrics.registerFont(TTFont('Amiri-Bold', 'TUN_NV/fonts/Amiri-1.003/Amiri-1.003/Amiri-Bold.ttf'))



# === Setup Logging ===
logging.basicConfig(
    filename="contract_generator.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# === Language and Contract Types Mapping ===
LANGUAGES = {
    "Arabic": {"folder": "template", "placeholder_prefix": "إدراج"},
    "English": {"folder": "template_AN", "placeholder_prefix": "Insert"},
    "French": {"folder": "template_FR", "placeholder_prefix": "Insérer"}
}

CONTRACT_TYPES = {
    "Arabic": {
        "عقد شغل محدد المدة": "CDD_AR_mdlxkl_s6a3nf_ogkj9c_krype6_w3asiw_vlgwsh_tu4lqs.txt",
        "عقد شغل غير محدد المدة": "CDI_AR_plgb8e_oqtr7w_a5iix4.txt",
        "عقد عمل حر": "Freelance_AR_lwskmb_jglzlz_pyn2kf.txt",
        "عقد كراء محل تجاري": "Commercial_Lease_AR.txt",
        "اتفاقية سرية وعدم إفصاح": "NDA_AR.txt",
        "عقد كراء محل سكنى": "Residential_Lease_AR.txt",
        "عقد إسداء خدمات": "Service_Contract_AR.txt",
        "عقد وعد بيع أصل تجاري": "Promise_Sale_Commercial_AR.txt"
    },
    "English": {
        "Fixed-Term Employment Contract": "CDD_EN.txt",
        "Indefinite-Term Employment Contract": "CDI_EN.txt",
        "Freelance Work Contract": "Freelance_EN.txt",
        "Commercial Lease Contract": "Commercial_Lease_EN.txt",
        "Non-Disclosure Agreement": "NDA_EN.txt",
        "Residential Lease Contract": "Residential_Lease_EN.txt",
        "Service Contract": "Service_Contract_EN.txt",
        "Promise to Sell Commercial Asset Contract": "Promise_Sale_Commercial_EN.txt"
    },
    "French": {
        "Contrat d'Emploi à Durée Déterminée": "CDD_FR.txt",
        "Contrat d'Emploi à Durée Indéterminée": "CDI_FR.txt",
        "Contrat de Travail Indépendant": "Freelance_FR.txt",
        "Contrat de Bail Commercial": "Commercial_Lease_FR.txt",
        "Accord de Non-Divulgation": "NDA_FR.txt",
        "Contrat de Bail Résidentiel": "Residential_Lease_FR.txt",
        "Contrat de Prestation de Services": "Service_Contract_FR.txt",
        "Contrat de Promesse de Vente d'Actif Commercial": "Promise_Sale_Commercial_FR.txt"
    }
}

# ---------------------------
# Fonts (centralized)
# ---------------------------

AMIRI_DIR = os.path.join("TUN_NV", "fonts")  # adjust if needed

def register_amiri_family():
    """
    Register the Amiri font family and map regular/bold/italic so ReportLab
    can resolve style names. Uses a single logical family name 'Amiri'.
    """
    try:
        reg = os.path.join(AMIRI_DIR, "Amiri-Regular.ttf")
        bold = os.path.join(AMIRI_DIR, "Amiri-Bold.ttf")
        ital = os.path.join(AMIRI_DIR, "Amiri-Slanted.ttf")        # Amiri uses 'Slanted'
        boldital = os.path.join(AMIRI_DIR, "Amiri-BoldSlanted.ttf")

        if not all(os.path.exists(p) for p in [reg, bold, ital, boldital]):
            logging.warning("Some Amiri font files are missing in TUN_NV/fonts. Falling back to available ones.")

        if os.path.exists(reg):
            pdfmetrics.registerFont(TTFont("Amiri", reg))  # <<< CHANGED (single name everywhere)
        if os.path.exists(bold):
            pdfmetrics.registerFont(TTFont("Amiri-Bold", bold))
        if os.path.exists(ital):
            pdfmetrics.registerFont(TTFont("Amiri-Italic", ital))
        if os.path.exists(boldital):
            pdfmetrics.registerFont(TTFont("Amiri-BoldItalic", boldital))

        # Map the family so ReportLab can pick bold/italic automatically
        pdfmetrics.registerFontFamily(
            "Amiri",
            normal="Amiri",
            bold="Amiri-Bold" if "Amiri-Bold" in pdfmetrics.getRegisteredFontNames() else "Amiri",
            italic="Amiri-Italic" if "Amiri-Italic" in pdfmetrics.getRegisteredFontNames() else "Amiri",
            boldItalic="Amiri-BoldItalic" if "Amiri-BoldItalic" in pdfmetrics.getRegisteredFontNames() else "Amiri"
        )

        logging.info("Amiri font family registered.")
    except Exception as e:
        logging.error(f"Failed to register Amiri fonts: {e}")

def arabic_styles():
    """Create paragraph styles for Arabic with the Amiri family."""
    styles = getSampleStyleSheet()

    arabic_heading = ParagraphStyle(
        'ArabicHeading',
        parent=styles['Heading1'],
        fontName='Amiri',                 # <<< CHANGED (use Amiri)
        fontSize=16,
        alignment=TA_RIGHT,
        spaceAfter=12,
        spaceBefore=12,
        rightIndent=0,
        leftIndent=0,
        leading=20
    )

    arabic_body = ParagraphStyle(
        'ArabicBody',
        parent=styles['Normal'],
        fontName='Amiri',                 # <<< CHANGED
        fontSize=12,
        alignment=TA_RIGHT,
        spaceAfter=6,
        spaceBefore=6,
        rightIndent=0,
        leftIndent=0,
        leading=18
    )

    english_body = ParagraphStyle(
        'EnglishBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        alignment=TA_LEFT,
        spaceAfter=6,
        spaceBefore=6
    )

    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Title'],
        fontName='Amiri',
        fontSize=18,
        alignment=TA_CENTER,
        spaceAfter=12
    )

    list_style = ParagraphStyle(
        'ListStyle',
        parent=styles['BodyText'],
        fontName='Amiri',
        fontSize=12,
        alignment=TA_RIGHT,
        leftIndent=20,
        firstLineIndent=-10,
        spaceAfter=4,
        leading=18
    )

    return {
        'arabic_heading': arabic_heading,
        'arabic_body': arabic_body,
        'english_body': english_body,
        'title_style': title_style,
        'list_style': list_style
    }

# ---------------------------
# Arabic shaping
# ---------------------------

RESHAPER = arabic_reshaper.ArabicReshaper(configuration={
    'use_unshaped_instead_of_isolated': True
})

def shape_arabic(text: str) -> str:
    if not text:
        return ""
    has_ar = any('\u0600' <= c <= '\u06FF' for c in text)
    if not has_ar:
        return text
    return get_display(RESHAPER.reshape(text))

# === Read and Parse Template ===
def read_template(template_path: str, language: str) -> Tuple[str, List[str]]:
    try:
        if not os.path.exists(template_path):
            logging.error(f"Template file {template_path} not found")
            print(f"❌ Template file {template_path} not found")
            print("Available templates:")
            templates_dir = os.path.join(os.getcwd(), LANGUAGES[language]["folder"])
            available_templates = [f for f in os.listdir(templates_dir) if f.endswith('.txt')]
            for t in available_templates:
                print(f"  - {t}")
            return "", []
        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()

        placeholder_prefix = LANGUAGES[language]["placeholder_prefix"]
        placeholders = re.findall(rf'\[{placeholder_prefix} ([^\]]+)\]', template)
        fields = [p.replace(" ", "_") for p in placeholders]

        seen = set()
        unique_fields = [f for f in fields if not (f in seen or seen.add(f))]
        logging.info(f"Extracted placeholders from {template_path}: {unique_fields}")
        return template, unique_fields
    except Exception as e:
        logging.error(f"Error reading template {template_path}: {e}")
        print(f"❌ Error reading template: {e}")
        return "", []

# === Load Contract Details ===
@retry(tries=3, delay=2, backoff=2)
def load_contract_details() -> Optional[Dict]:
    try:
        if not os.path.exists("conversation_log.json"):
            logging.error("conversation_log.json not found")
            print("❌ conversation_log.json not found. Please run RAG_AG.py to collect details.")
            return None
        with open("conversation_log.json", "r", encoding="utf-8") as f:
            lines = f.readlines()
            if not lines:
                logging.error("conversation_log.json is empty")
                print("❌ conversation_log.json is empty. Please run RAG_AG.py to collect details.")
                return None
            latest_interaction = json.loads(lines[-1])
            details = latest_interaction.get("structured_info", {}).get("details", {})
            contract_type = details.get("contract_type", "")
            language = details.get("language", "")
            if not contract_type or not language or language not in CONTRACT_TYPES or contract_type not in CONTRACT_TYPES[language]:
                logging.error(f"Invalid or missing contract_type ({contract_type}) or language ({language}) in conversation_log.json")
                print(f"❌ Invalid or missing contract type ({contract_type}) or language ({language})")
                return None
            template_path = os.path.join(LANGUAGES[language]["folder"], CONTRACT_TYPES[language][contract_type])
            template, template_fields = read_template(template_path, language)
            if not template:
                logging.error(f"Failed to load template for {contract_type} in {language}")
                print(f"❌ Failed to load template for {contract_type} in {language}")
                return None
            missing_fields = [field for field in template_fields if field not in details or not details[field]]
            if missing_fields:
                logging.error(f"Missing or empty required fields in conversation_log.json: {missing_fields}")
                print(f"⚠️ Warning: Template missing required fields: {', '.join(missing_fields)}. Please run RAG_AG.py again to collect all required details.")
                return None
            details["template_path"] = template_path
            details["language"] = language
            logging.info("Successfully loaded contract details from conversation_log.json")
            return details
    except Exception as e:
        logging.error(f"Error loading contract details: {e}")
        print(f"❌ Error loading contract details: {e}")
        return None

# === Generate Contract Reference ===
def generate_contract_ref() -> str:
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    return f"CON-{timestamp}-{uuid.uuid4().hex[:8]}"

# === Escape Special Characters for Paragraph XML ===
def escape_pdf_text(text: str) -> str:
    # <<< CHANGED: only escape XML special chars; parentheses/backslashes break text unnecessarily
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
    )

# === Fill Template with Details ===
def fill_template(template: str, details: Dict) -> str:
    filled_template = template
    language = details.get("language", "Arabic")
    placeholder_prefix = LANGUAGES[language]["placeholder_prefix"]
    for field in details:
        if field in ["template_path", "contract_type", "language"]:
            continue
        placeholder = f"[{placeholder_prefix} {field.replace('_', ' ')}]"
        value = escape_pdf_text(str(details.get(field, "")))
        filled_template = filled_template.replace(placeholder, value)
    return filled_template

# === Parse Template into Flowables (Arabic-aware) ===
def parse_template_to_flowables(template_content: str, contract_ref: str, language: str) -> List:
    register_amiri_family()  # <<< CHANGED: register once here
    st = arabic_styles()

    flowables = []
    lines = template_content.split("\n")

    # Simple heuristics for headings / lists
    def is_heading(line: str) -> bool:
        if language == "Arabic":
            return bool(re.match(r"^(المادة|البند|الديباجة|الملحق|\d+[\.\)] )", line))
        return line.startswith(("Section", "Article", "Clause")) or bool(re.match(r"^\d+[\.\)] ", line))

    def is_list_item(line: str) -> bool:
        return bool(re.match(r"^[A-Z]\.|^\d+\.|^-\s|^•\s", line))

    for raw in lines:
        line = raw.strip()
        if not line:
            flowables.append(Spacer(1, 6))
            continue

        if language == "Arabic":
            processed = shape_arabic(line)  # <<< CHANGED: single shaping point
            style = st['arabic_heading'] if is_heading(line) else st['arabic_body']
            if is_list_item(line):
                style = st['list_style']
            flowables.append(Paragraph(processed, style))
        else:
            style = st['english_body']
            txt = line
            if is_heading(line):
                txt = f"<b>{escape_pdf_text(line)}</b>"
            else:
                txt = escape_pdf_text(line)
            flowables.append(Paragraph(txt, style))

        flowables.append(Spacer(1, 3))

    # Add a simple compliance notice (no emoji to avoid missing-glyph issues)
    notice = {
        "Arabic": "تنبيه: يرجى مراجعة العقد من قبل محامٍ مقيم في تونس لضمان الامتثال.",
        "English": "Note: Please have the contract reviewed by a Tunisian-based lawyer to ensure compliance.",
        "French": "Remarque : Veuillez faire examiner le contrat par un avocat basé en Tunisie pour garantir la conformité."
    }
    flowables.append(Spacer(1, 12))
    if language == "Arabic":
        flowables.append(Paragraph(shape_arabic(notice["Arabic"]), st['arabic_body']))
    else:
        flowables.append(Paragraph(escape_pdf_text(notice[language]), st['english_body']))

    return flowables

# === Generate PDF ===
@retry(tries=3, delay=2, backoff=2)
def generate_pdf(details: Dict, contract_ref: str, output_path: str) -> bool:
    try:
        template_path = details.get("template_path")
        language = details.get("language", "Arabic")
        if not template_path:
            logging.error("No template path found in details")
            print("No template path found in details")
            return False

        template, template_fields = read_template(template_path, language)
        for field in template_fields:
            if field not in details or not details[field]:
                logging.error(f"Invalid or empty value for field: {field}")
                print(f"Invalid or empty value for field: {field}")
                return False

        filled_template = fill_template(template, details)

        # Preview
        print("\nPreview of Filled Contract:")
        print("-" * 80)
        print(filled_template)
        print("-" * 80)

        confirm_prompt = {
            "Arabic": "هل معاينة العقد تبدو صحيحة؟ (نعم/لا): ",
            "English": "Does the contract preview look correct? (yes/no): ",
            "French": "L'aperçu du contrat semble-t-il correct ? (oui/non) : "
        }
        confirm = input(f"\n{confirm_prompt[language]}").strip().lower()
        if confirm not in ("yes", "oui", "نعم", "y", "o"):
            print("PDF generation cancelled. Please run RAG_AG.py to update details.")
            return False

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=inch,
            leftMargin=inch,
            topMargin=inch,
            bottomMargin=inch,
            title=f"Contract {contract_ref}",
            author="Contract Generator"
        )

        def add_page_numbers(canvas, doc):
            page_num = canvas.getPageNumber()
            text = f"Page {page_num}  Contract Ref: {contract_ref}"
            # Page footer can stay Latin
            canvas.setFont("Helvetica", 9)
            canvas.drawString(inch, 0.75 * inch, text)

        content = parse_template_to_flowables(filled_template, contract_ref, language)

        # If you generate any tables in Arabic elsewhere, ensure their font is Amiri:
        # Example: table.setStyle(TableStyle([('FONT', (0,0), (-1,-1), 'Amiri'), ... ]))

        if not content:
            logging.error("No content generated for PDF")
            return False

        doc.build(content, onFirstPage=add_page_numbers, onLaterPages=add_page_numbers)
        logging.info(f"PDF generated successfully at {output_path}")
        print(f"✅ PDF generated successfully at {output_path}")
        return True

    except Exception as e:
        logging.error(f"Error generating PDF: {e}")
        print(f"❌ Error generating PDF: {e}")
        return False

# === Helpers ===
def validate_arabic_content(text: str) -> bool:
    if not text:
        return False
    arabic_chars = any('\u0600' <= char <= '\u06FF' for char in text)
    n_ratio = text.count('n') / len(text) if text else 0
    return arabic_chars and n_ratio < 0.5

# === Orchestration ===
def generate_contract():
    details = load_contract_details()
    if not details:
        print("❌ Failed to load contract details. Ensure RAG_AG.py has run and saved all required details.")
        return

    contract_ref = generate_contract_ref()
    print(f"📋 Generated Contract Reference: {contract_ref}")

    output_dir = "contracts"
    pdf_file = os.path.join(output_dir, f"contract_{contract_ref}.pdf")

    if not generate_pdf(details, contract_ref, pdf_file):
        print("❌ Failed to generate PDF. Check contract_generator.log for details.")
        return

    print(f"🎉 Contract PDF generated successfully at {pdf_file}")
    language = details.get("language", "Arabic")
    compliance_message = {
        "Arabic": "تنبيه: يرجى مراجعة العقد من قبل محامٍ مقيم في تونس لضمان الامتثال.",
        "English": "Note: Please have the contract reviewed by a Tunisian-based lawyer to ensure compliance.",
        "French": "Remarque : Veuillez faire examiner le contrat par un avocat basé en Tunisie pour garantir la conformité."
    }
    print(compliance_message[language])

if __name__ == "__main__":
    generate_contract()
