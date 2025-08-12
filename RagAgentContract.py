import json
import os
import logging
import uuid
import re
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib import colors
from typing import Dict, Optional, List
from retry import retry

# === Setup Logging ===
logging.basicConfig(filename="contract_generator.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# === Contract Types and Template Mapping ===
CONTRACT_TYPES = {
    "عقد شغل محدد المدة": "template/CDD_AR_mdlxkl_s6a3nf_ogkj9c_krype6_w3asiw_vlgwsh_tu4lqs.txt",
    "عقد شغل غير محدد المدة": "template/CDI_AR_plgb8e_oqtr7w_a5iix4.txt",
    "عقد عمل حر": "template/Freelance_AR_lwskmb_jglzlz_pyn2kf.txt"
}

# === Read and Parse Template ===
def read_template(template_path: str) -> tuple[str, List[str]]:
    try:
        if not os.path.exists(template_path):
            logging.error(f"Template file {template_path} not found")
            print(f"❌ Template file {template_path} not found")
            print("Available templates:")
            templates_dir = os.path.join(os.getcwd(), "template")
            available_templates = [f for f in os.listdir(templates_dir) if f.endswith('.txt')]
            for t in available_templates:
                print(f"  - {t}")
            return "", []
        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()
        # Extract placeholders like [إدراج ...]
        placeholders = re.findall(r'\[إدراج ([^\]]+)\]', template)
        # Convert to field names (e.g., "اسم الشركة" -> "اسم_الشركة")
        fields = [p.replace(" ", "_") for p in placeholders]
        # Remove duplicates while preserving order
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
            print("❌ conversation_log.json not found. Please run RagAgentLabour.py to collect details.")
            return None
        with open("conversation_log.json", "r", encoding="utf-8") as f:
            lines = f.readlines()
            if not lines:
                logging.error("conversation_log.json is empty")
                print("❌ conversation_log.json is empty. Please run RagAgentLabour.py to collect details.")
                return None
            latest_interaction = json.loads(lines[-1])
            details = latest_interaction.get("structured_info", {}).get("details", {})
            contract_type = details.get("contract_type", "")
            if not contract_type or contract_type not in CONTRACT_TYPES:
                logging.error(f"Invalid or missing contract_type in conversation_log.json: {contract_type}")
                print(f"❌ Invalid or missing contract type: {contract_type}")
                return None
            template_path = CONTRACT_TYPES[contract_type]
            template, template_fields = read_template(template_path)
            if not template:
                logging.error(f"Failed to load template for {contract_type}")
                print(f"❌ Failed to load template for {contract_type}")
                return None
            missing_fields = [field for field in template_fields if field not in details or not details[field]]
            if missing_fields:
                logging.error(f"Missing or empty required fields in conversation_log.json: {missing_fields}")
                print(f"⚠️ Warning: Template missing required fields: {', '.join(missing_fields)}. Please run RagAgentLabour.py again to collect all required details.")
                return None
            details["template_path"] = template_path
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

# === Escape Special Characters for PDF ===
def escape_pdf_text(text: str) -> str:
    special_chars = {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        "(": "\\(",
        ")": "\\)",
        "\\": "\\\\"
    }
    for char, escaped in special_chars.items():
        text = text.replace(char, escaped)
    return text

# === Fill Template with Details ===
def fill_template(template: str, details: Dict) -> str:
    filled_template = template
    for field in details:
        if field == "template_path":
            continue
        placeholder = f"[إدراج {field.replace('_', ' ')}]"
        value = escape_pdf_text(str(details.get(field, "")))
        filled_template = filled_template.replace(placeholder, value)
    return filled_template

# (Rest of your PDF generation code remains the same)
# === Parse Template into PDF Flowables ===
def parse_template_to_flowables(filled_template: str, contract_ref: str) -> List:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        name="TitleStyle",
        parent=styles["Title"],
        fontSize=16,
        alignment=TA_CENTER,
        spaceAfter=12
    )
    heading_style = ParagraphStyle(
        name="HeadingStyle",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=12,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        name="BodyStyle",
        parent=styles["BodyText"],
        fontSize=10,
        leading=12,
        spaceAfter=6
    )
    list_style = ParagraphStyle(
        name="ListStyle",
        parent=styles["BodyText"],
        fontSize=10,
        leading=12,
        leftIndent=20,
        firstLineIndent=-10,
        spaceAfter=4
    )

    content = []
    lines = filled_template.split("\n")
    in_table = False
    table_data = []

    for line in lines:
        line = line.strip()
        if not line:
            content.append(Spacer(1, 0.1 * inch))
            continue

        # Handle Title
        if line.startswith(("Flexible Work Contract", "Full-Time Non-UAE Contract", 
                           "Full-Time UAE Citizen Contract", "Part-Time Contract",
                           "Remote Work Contract", "Temporary Employment Contract",
                           "Unlimited Term Contract")):
            content.append(Paragraph(line, title_style))
            content.append(Spacer(1, 0.2 * inch))
            continue

        # Handle Headings
        if re.match(r"^(PARTIES TO THIS AGREEMENT|EMPLOYEE DETAILS|REQUEST DETAILS|ACKNOWLEDGEMENT|PROPOSED WORK SCHEDULE|ADDITIONAL DETAILS|MANAGER DECISION|OTHER AGREED MATTERS|REVIEW PROCEDURES|POSITION AND DEPARTMENT|CONTRACT TERM|SALARY AND BENEFITS|WORKING HOURS|PROBATION PERIOD|TERMINATION|CONFIDENTIALITY|REMOTE WORK ARRANGEMENTS|Article \(\d+\):|Clause \(\d+\)|Preamble|Appendix \d+)", line):
            content.append(Paragraph(f"<b>{line}</b>", heading_style))
            in_table = False
            if table_data:
                table = Table(table_data, colWidths=[100, 150, 150])
                table.setStyle(TableStyle([
                    ('GRID', (0,0), (-1,-1), 1, colors.black),
                    ('FONT', (0,0), (-1,0), 'Helvetica-Bold'),
                    ('FONT', (0,1), (-1,-1), 'Helvetica'),
                    ('ALIGN', (0,0), (-1,-1), 'LEFT'),
                    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                    ('FONTSIZE', (0,0), (-1,-1), 10),
                ]))
                content.append(table)
                table_data = []
            if line == "PROPOSED WORK SCHEDULE":
                in_table = True
                table_data.append(["Day", "Times (e.g. 9am-5pm)", "Location (e.g. Office/Home)"])
            continue

        # Handle Table Rows
        if in_table and re.match(r"^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s*\|", line):
            parts = line.split("|")
            if len(parts) == 3:
                table_data.append([parts[0].strip(), parts[1].strip(), parts[2].strip()])
            continue

        # Handle List Items
        if re.match(r"^[A-Z]\.|^\d+\.|^-\s", line):
            content.append(Paragraph(line, list_style))
            continue
        if line.startswith("• "):
            content.append(Paragraph(line, list_style))
            continue

        # Handle Signatures
        if line.startswith(("Signature", "Employee Signature:", "Manager Signature:", "Employer Signature:", "Date:")):
            content.append(Paragraph(line, body_style))
            continue

        # Default to Body Text
        content.append(Paragraph(line, body_style))

    # Append final table if exists
    if table_data:
        table = Table(table_data, colWidths=[100, 150, 150])
        table.setStyle(TableStyle([
            ('GRID', (0,0), (-1,-1), 1, colors.black),
            ('FONT', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONT', (0,1), (-1,-1), 'Helvetica'),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('FONTSIZE', (0,0), (-1,-1), 10),
        ]))
        content.append(table)

    # Add compliance notice
    content.append(Spacer(1, 0.2 * inch))
    content.append(Paragraph("⚠️ Please have the contract reviewed by a Dubai-based lawyer to ensure compliance.", body_style))

    return content

# === Generate PDF ===
@retry(tries=3, delay=2, backoff=2)
def generate_pdf(details: Dict, contract_ref: str, output_path: str) -> bool:
    try:
        # Validate details
        template_path = details.get("template_path")
        if not template_path:
            logging.error("No template path found in details")
            print("❌ No template path found in details")
            return False
        template, template_fields = read_template(template_path)
        for field in template_fields:
            if field not in details or not details[field]:
                logging.error(f"Invalid or empty value for field: {field}")
                print(f"❌ Invalid or empty value for field: {field}")
                return False

        # Read and fill template
        filled_template = fill_template(template, details)

        # Preview filled template
        print("\n📄 Preview of Filled Contract:")
        print("-" * 80)
        print(filled_template)
        print("-" * 80)
        confirm = input("\nDoes the contract preview look correct? (yes/no): ").strip().lower()
        if confirm != "yes":
            print("❌ PDF generation cancelled. Please run RagAgentLabour.py to update details.")
            return False

        # Create PDF
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=inch,
            leftMargin=inch,
            topMargin=inch,
            bottomMargin=inch
        )

        # Add header and footer
        def add_page_numbers(canvas, doc):
            page_num = canvas.getPageNumber()
            text = f"Page {page_num}  Contract Ref: {contract_ref}"
            canvas.setFont("Helvetica", 9)
            canvas.drawString(inch, 0.75 * inch, text)

        # Generate flowables
        content = parse_template_to_flowables(filled_template, contract_ref)
        doc.build(content, onFirstPage=add_page_numbers, onLaterPages=add_page_numbers)
        logging.info(f"PDF generated successfully at {output_path}")
        return True
    except Exception as e:
        logging.error(f"Error generating PDF: {e}")
        print(f"❌ Error generating PDF: {e}")
        return False

# === Main Contract Generation Function ===
def generate_contract():
    # Load details from first agent
    details = load_contract_details()
    if not details:
        print("❌ Failed to load contract details. Ensure RagAgentLabour.py has run and saved all required details.")
        return

    # Generate contract reference
    contract_ref = generate_contract_ref()
    print(f"📋 Generated Contract Reference: {contract_ref}")

    # Define output path
    output_dir = "contracts"
    pdf_file = os.path.join(output_dir, f"contract_{contract_ref}.pdf")

    # Generate PDF
    if not generate_pdf(details, contract_ref, pdf_file):
        print("❌ Failed to generate PDF. Check contract_generator.log for details.")
        return

    print(f"🎉 Contract PDF generated successfully at {pdf_file}")
    print("⚠️ Please have the contract reviewed by a Tunisian-based lawyer to ensure compliance.")

if __name__ == "__main__":
    generate_contract()
