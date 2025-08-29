import PyPDF2
import os

def pdf_to_text(pdf_path):
    """Convertit un PDF en fichier texte avec le même nom"""
    try:
        # Génère le nom du fichier de sortie
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        txt_path = f"{base_name}.txt"
        
        # Conversion du PDF
        with open(pdf_path, 'rb') as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)
            text = "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
        
        # Sauvegarde en texte
        with open(txt_path, 'w', encoding='utf-8') as txt_file:
            txt_file.write(text)
            
        print(f"✅ {pdf_path} -> {txt_path}")
        return True
    
    except Exception as e:
        print(f"❌ Erreur avec {pdf_path}: {str(e)}")
        return False

# Liste de tous vos fichiers PDF
pdf_files = [
    r"c:\Users\Dell\Desktop\tunisian templates\code du travail.pdf",
    r"c:\Users\Dell\Desktop\tunisian templates\contrats.pdf",
    r"c:\Users\Dell\Desktop\tunisian templates\CODE DE COMMERCE.pdf",
    r"c:\Users\Dell\Desktop\tunisian templates\code des obligations et des contrats.pdf",
    r"c:\Users\Dell\Desktop\tunisian templates\Loi 63-2004 Fr.pdf",
    r"c:\Users\Dell\Desktop\tunisian templates\Loi 77_37 rapport entre proprietaire et locataire de locaux a usage commercial fr.pdf"
]

# Traitement
print("Début de la conversion...")
success_count = sum(pdf_to_text(pdf) for pdf in pdf_files)
print(f"Terminé : {success_count}/{len(pdf_files)} fichiers convertis avec succès")