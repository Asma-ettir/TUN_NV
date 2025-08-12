import PyPDF2

def pdf_to_text(pdf_path, txt_path):
    with open(pdf_path, 'rb') as pdf_file:
        reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        
    with open(txt_path, 'w', encoding='utf-8') as txt_file:
        txt_file.write(text)
    print(f"Text saved to {txt_path}")

# Fixed path (using raw string)
pdf_to_text(r"c:\Users\Dell\Desktop\tunisian templates\code du travail.pdf", "tunisian_labor_code.txt")