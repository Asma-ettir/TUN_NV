import re
import os
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional
import PyPDF2

class EnhancedLawEmbedder:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path="./enhanced_legal_db")
        self.collection = self.client.get_or_create_collection(
            name="tunisian_laws_txt",
            metadata={"hnsw:space": "cosine", "description": "Base de connaissances juridiques tunisiennes"}
        )
        self.special_laws = {
            "2004-63": {
                "name": "Loi n°2004-63 sur la protection des données",
                "priority": 10,
                "keywords": ["données personnelles", "consentement", "vie privée"]
            }
        }

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extrait le texte d'un fichier PDF avec gestion des erreurs"""
        try:
            with open(pdf_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            print(f"❌ Erreur lecture PDF {pdf_path}: {str(e)}")
            return ""

    def process_law_text(self, text: str, law_name: str) -> Tuple[List[str], List[Dict]]:
        """Traite un texte de loi et retourne articles et métadonnées"""
        # Normalisation du texte
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Découpage amélioré des articles
        article_chunks = re.split(r'(?=Article\s*[\(\[]?\s*\d{1,3}\s*[\)\]]?\s*[:.-]?)', text)
        article_chunks = [chunk.strip() for chunk in article_chunks if chunk.strip()]

        documents = []
        metadatas = []
        article_counter = {}

        for i, chunk in enumerate(tqdm(article_chunks, desc=f"Traitement {law_name}")):
            # Extraction améliorée du numéro d'article
            match = re.search(r'Article\s*[\(\[]?\s*(\d{1,3})\s*[\)\]]?', chunk)
            article_num = match.group(1) if match else f"unknown_{i+1}"
            
            # Gestion des doublons
            if article_num in article_counter:
                article_counter[article_num] += 1
                unique_id = f"{article_num}_{article_counter[article_num]}"
            else:
                article_counter[article_num] = 1
                unique_id = article_num
            
            # Nettoyage du contenu de l'article
            content = re.sub(r'^Article\s*[\(\[]?\s*\d+\s*[\)\]]?\s*[:-]?\s*', '', chunk)
            content = content.strip()
            
            # Détection des lois spéciales
            law_priority = 1
            for law_id, law_info in self.special_laws.items():
                if law_id in law_name:
                    law_priority = law_info["priority"]
                    break
            
            documents.append(content)
            metadatas.append({
                "article": article_num,
                "unique_id": unique_id,
                "law": law_name,
                "source": law_name,
                "priority": law_priority,
                "type": self._detect_law_type(law_name, content)
            })

        return documents, metadatas

    def _detect_law_type(self, law_name: str, content: str) -> str:
        """Détecte le type de loi"""
        content = content.lower()
        if any(keyword in law_name.lower() or keyword in content 
               for keyword in ["donnée", "vie privée", "protection"]):
            return "protection_donnees"
        elif any(keyword in law_name.lower() or keyword in content
                for keyword in ["travail", "employé", "salarié"]):
            return "droit_travail"
        return "autre"

    def add_law_file(self, file_path: str):
        """Ajoute un fichier de loi à la base"""
        try:
            if file_path.endswith('.pdf'):
                text = self.extract_text_from_pdf(file_path)
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            
            if not text.strip():
                print(f"⚠️ Fichier vide ignoré: {file_path}")
                return False

            law_name = os.path.splitext(os.path.basename(file_path))[0]
            documents, metadatas = self.process_law_text(text, law_name)
            
            if not documents:
                print(f"⚠️ Aucun article trouvé dans: {file_path}")
                return False

            embeddings = self.model.encode(documents, 
                                        show_progress_bar=True,
                                        batch_size=32,
                                        convert_to_tensor=False).tolist()

            ids = [f"{meta['law']}_art_{meta['unique_id']}" for meta in metadatas]
            
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            print(f"✅ {len(documents)} articles ajoutés depuis {law_name}")
            return True
            
        except Exception as e:
            print(f"❌ Erreur traitement {file_path}: {str(e)}")
            return False

    def process_directory(self, dir_path: str):
        """Traite tous les fichiers de loi d'un répertoire"""
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"Répertoire introuvable: {dir_path}")

        law_files = [f for f in os.listdir(dir_path) if f.endswith(('.txt', '.pdf'))]
        print(f"\n📚 Détection de {len(law_files)} fichiers juridiques:")
        
        success_count = 0
        for law_file in law_files:
            file_path = os.path.join(dir_path, law_file)
            print(f"\n🔹 Traitement: {law_file}")
            
            if self.add_law_file(file_path):
                success_count += 1
        
        print(f"\n📊 Résumé: {success_count}/{len(law_files)} fichiers traités avec succès")
        self._print_collection_stats()

    def _print_collection_stats(self):
        """Affiche les statistiques de la collection"""
        stats = self.collection.count()
        print(f"\n🏛️ Base de connaissances juridique:")
        print(f"- Articles totaux: {stats}")
        
        # Comptage par type de loi
        type_counts = {}
        for meta in self.collection.get()['metadatas']:
            law_type = meta.get('type', 'inconnu')
            type_counts[law_type] = type_counts.get(law_type, 0) + 1
        
        print("\n📝 Répartition par type:")
        for law_type, count in type_counts.items():
            print(f"- {law_type}: {count} articles")

if __name__ == "__main__":
    embedder = EnhancedLawEmbedder()
    
    print("""
    ╔════════════════════════════════╗
    ║  SYSTÈME JURIDIQUE TUNISIEN    ║
    ║    Embedding des Lois          ║
    ╚════════════════════════════════╝
    """)
    
    # Configurer le chemin vers vos lois
    LAWS_DIR = "tunisian_laws_txt"
    
    try:
        embedder.process_directory(LAWS_DIR)
        
        # Test de requête sur la protection des données
        print("\n🧪 Test requête 'protection données personnelles':")
        results = embedder.collection.query(
            query_texts=["consentement au traitement des données personnelles"],
            n_results=3,
            where={"type": "protection_donnees"}
        )
        
        for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            print(f"\n{i+1}. {meta['law']} - Article {meta['article']}")
            print(f"   {doc[:200]}...")
            
    except Exception as e:
        print(f"❌ Erreur critique: {str(e)}")