import re
import chromadb
from sentence_transformers import SentenceTransformer

# Step 1: Load and read the text file
with open("law_33_2021_nettoyé.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Step 2: Split text into chunks by article
article_chunks = re.split(r'(?=Article\s*\(?\d{1,3}\)?)', text)
article_chunks = [chunk.strip() for chunk in article_chunks if chunk.strip()]

# Step 3: Extract metadata (e.g., article number)
documents = []
metadatas = []
article_counter = {}  # Track occurrences of each article number

for i, chunk in enumerate(article_chunks):
    match = re.match(r'Article\s*\(?(\d{1,3})\)?', chunk)
    article_num = match.group(1) if match else f"unknown_{i}"
    
    # Handle duplicates by adding a suffix
    if article_num in article_counter:
        article_counter[article_num] += 1
        unique_article_id = f"{article_num}_{article_counter[article_num]}"
    else:
        article_counter[article_num] = 1
        unique_article_id = article_num
    
    documents.append(chunk)
    metadatas.append({
        "article": article_num,
        "unique_id": unique_article_id,
        "chunk_index": i
    })

# Step 4: Generate embeddings using SentenceTransformer
print("🔍 Generating embeddings...")
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(documents, show_progress_bar=True).tolist()

# Step 5: Initialize ChromaDB client (NEW API)
client = chromadb.PersistentClient(path="./chroma_db")

# Step 6: Create or get a collection
collection = client.get_or_create_collection(name="uae_labor_law_33_2021")

# Step 7: Insert documents with metadata
collection.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=[f"article_{meta['unique_id']}" for meta in metadatas]
)

print("✅ All articles embedded and stored in ChromaDB.")
print(f"📊 Processed {len(documents)} document chunks")

# Print summary of articles found
print("\n📋 Article summary:")
unique_articles = set(meta['article'] for meta in metadatas)
print(f"Found {len(unique_articles)} unique articles: {sorted(unique_articles, key=lambda x: int(x) if x.isdigit() else float('inf'))}")

# Check for duplicates
duplicates = [article for article, count in article_counter.items() if count > 1]
if duplicates:
    print(f"⚠️  Found duplicate articles: {duplicates}")
    for dup in duplicates:
        print(f"   Article {dup} appears {article_counter[dup]} times")

# Optional: Test a simple query
print("\n🔍 Testing query functionality...")
query_results = collection.query(
    query_texts=["employee rights"],
    n_results=3
)

print(f"Found {len(query_results['documents'][0])} relevant articles:")
for i, doc in enumerate(query_results['documents'][0]):
    article_id = query_results['ids'][0][i]
    article_meta = query_results['metadatas'][0][i]
    print(f"- {article_id} (Article {article_meta['article']}): {doc[:100]}...")