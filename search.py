
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

client = QdrantClient(path="qdrant_data")

question = "I cannot remember my login password"

query_vector = model.encode(
    question,
    normalize_embeddings=True
)

results = client.query_points(
    collection_name="faqs",
    query=query_vector.tolist(),
    limit=3
).points

print("\nUser question:", question)
print("\nTop 3 matching FAQs:")

for result in results:
    print("\nFAQ ID:", result.id)
    print("Question:", result.payload["question"])
    print("Answer:", result.payload["answer"])
    print("Similarity:", round(result.score, 3))

client.close()
