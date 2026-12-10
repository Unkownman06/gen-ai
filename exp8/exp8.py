
import chromadb
from sentence_transformers import SentenceTransformer

# Step 1: Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Step 2: Create ChromaDB client
client = chromadb.Client()

# Step 3: Create collection
collection = client.create_collection(
    name="heatwave_data"
)

# Step 4: Heatwave monitoring text data
documents = [
    "Heatwaves are periods of extremely high temperature.",
    "High temperatures can cause dehydration and heat stroke.",
    "Drink plenty of water during heatwave conditions.",
    "Avoid going outside during peak afternoon hours.",
    "Weather stations monitor temperature and humidity.",
    "Planting trees helps reduce urban heat.",
    "Heatwave alerts warn people about extreme temperatures.",
    "Wear light cotton clothes during hot weather.",
    "Farmers should provide sufficient water to crops.",
    "High temperatures can affect human health and agriculture."
]

# Step 5: Generate vector embeddings
embeddings = model.encode(documents)

# Step 6: Store data in vector database
collection.add(
    documents=documents,
    embeddings=embeddings.tolist(),
    ids=[str(i) for i in range(len(documents))]
)

print("Data stored successfully in vector database!")

# Step 7: Accept user query
query = input("\nEnter your query: ")

# Step 8: Generate query embedding
query_embedding = model.encode([query])

# Step 9: Retrieve similar chunks using cosine similarity
results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=3
)

# Step 10: Display results
print("\nMost Relevant Heatwave Information:")

for i, document in enumerate(results["documents"][0]):
    print("\nResult", i + 1)
    print("Text:", document)

print("\nCosine Similarity Search Completed!")
