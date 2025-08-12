import os
import re
from sentence_transformers import SentenceTransformer
import chromadb
from langchain_core.documents import Document

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Delete existing collection if it exists
try:
    client.delete_collection(name="tunisian_labor_code")
    print("Deleted existing collection")
except:
    print("No existing collection to delete")

# Create new collection
collection = client.create_collection(name="tunisian_labor_code")
print("Created new collection")

# Rest of your code...
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

with open("tunisian_labor_code.txt", "r", encoding="utf-8") as f:
    text = f.read()

documents = []
# Updated pattern to match the article format in your file
article_pattern = re.compile(r"Article (\d+)(?: bis| ter| quater| quinter)?\.- (.+?)(?=Article \d+|$)", re.DOTALL)
for match in article_pattern.finditer(text):
    article_num = match.group(1).strip()
    modifier = ""
    if match.group(0).split()[1].endswith("bis"):
        modifier = " bis"
    elif match.group(0).split()[1].endswith("ter"):
        modifier = " ter"
    elif match.group(0).split()[1].endswith("quater"):
        modifier = " quater"
    elif match.group(0).split()[1].endswith("quinter"):
        modifier = " quinter"
    
    full_article_num = f"Article {article_num}{modifier}"
    content = match.group(2).strip()
    if content:
        documents.append(
            Document(
                page_content=content,
                metadata={"article": full_article_num}
            )
        )

for i, doc in enumerate(documents, 1):
    embedding = embedding_model.encode(doc.page_content).tolist()
    collection.add(
        documents=[doc.page_content],
        metadatas=[doc.metadata],
        ids=[f"art_{i}"]
    )
    print(f"Added {doc.metadata['article']}")

print(f"\n✅ Success! Added {len(documents)} articles.")