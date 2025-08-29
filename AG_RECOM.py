import chromadb
from sentence_transformers import SentenceTransformer
from typing import Dict, List
import PyPDF2
import re

class EnhancedLegalAgent:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path="./enhanced_legal_db")
        self.collection = self.client.get_or_create_collection(
            name="tunisian_laws_enhanced",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Base de connaissances étendue
        self.legal_knowledge = {
            "jours_feries": {
                "source": "Code du travail tunisien",
                "articles": ["Article 15", "Article 16"],
                "content": {
                    "Article 15": "Les jours fériés légaux sont: 1er janvier, 20 mars, 9 avril...",
                    "Article 16": "Travail les jours fériés doit être payé double"
                }
            },
            "problemes_contractuels": {
                "source": "Code des obligations et des contrats",
                "articles": ["Article 258", "Article 260"],
                "content": {
                    "Article 258": "Tout contrat peut être résilié en cas de violation substantielle",
                    "Article 260": "Les vices cachés dans un contrat engagent la responsabilité du rédacteur"
                }
            }
        }
        self._initialize_enhanced_knowledge()

    def _initialize_enhanced_knowledge(self):
        """Initialise la base de connaissances améliorée"""
        documents = []
        metadatas = []
        
        # Ajout des jours fériés
        jours_feries = self.legal_knowledge["jours_feries"]
        for art, content in jours_feries["content"].items():
            documents.append(content)
            metadatas.append({
                "type": "jours_feries",
                "article": art,
                "source": jours_feries["source"]
            })
        
        # Ajout des problèmes contractuels
        problemes = self.legal_knowledge["problemes_contractuels"]
        for art, content in problemes["content"].items():
            documents.append(content)
            metadatas.append({
                "type": "problemes_contractuels",
                "article": art,
                "source": problemes["source"]
            })
        
        if documents:
            embeddings = self.model.encode(documents).tolist()
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=[f"doc_{i}" for i in range(len(documents))]
            )

    def get_legal_advice(self, question: str) -> Dict:
        """Fournit des conseils juridiques pertinents"""
        # Détection du type de question
        question_type = self._detect_question_type(question)
        
        if not question_type:
            return {
                "error": "Je suis spécialisé en droit tunisien des contrats. Pouvez-vous reformuler votre question ?"
            }
        
        # Recherche dans la base de connaissances
        results = self.collection.query(
            query_texts=[question],
            n_results=2,
            where={"type": question_type} if question_type != "autre" else None
        )
        
        # Préparation de la réponse
        response = {
            "question_type": question_type,
            "legal_references": self.legal_knowledge.get(question_type, {}),
            "relevant_articles": []
        }
        
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            response["relevant_articles"].append({
                "article": meta["article"],
                "content": doc,
                "source": meta["source"]
            })
        
        return response

    def _detect_question_type(self, question: str) -> str:
        """Détecte le type de question"""
        question = question.lower()
        
        if any(word in question for word in ["jour férié", "fériés", "congé légal"]):
            return "jours_feries"
        elif any(word in question for word in ["problème", "litige", "conflit", "résilier"]):
            return "problemes_contractuels"
        return "autre"

    def interactive_session(self):
        """Session interactive améliorée"""
        print("⚖️ Assistant Juridique Tunisien - Version Expert")
        print("Tapez 'quit' pour quitter\n")
        
        while True:
            question = input("\nPosez votre question juridique: ")
            if question.lower() == 'quit':
                break
            
            advice = self.get_legal_advice(question)
            
            if "error" in advice:
                print(f"\n❌ {advice['error']}")
                continue
            
            print(f"\n📜 Réponse pour: {question}")
            
            if advice["legal_references"]:
                print(f"\n🔗 Références légales:")
                print(f"- {advice['legal_references']['source']}")
                print(f"- Articles: {', '.join(advice['legal_references']['articles'])}")
            
            if advice["relevant_articles"]:
                print("\n📌 Extraits pertinents:")
                for art in advice["relevant_articles"]:
                    print(f"\n{art['article']} ({art['source']}):")
                    print(f"{art['content']}\n")
            else:
                print("\nℹ️ Aucun texte juridique trouvé directement pertinent.")

# Exemple d'utilisation
if __name__ == "__main__":
    agent = EnhancedLegalAgent()
    agent.interactive_session()