
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from faq_data import faqs

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

questions = [faq["question"] for faq in faqs]

print("Generating embeddings...")
vectors = model.encode(questions, normalize_embeddings=True)

print("Embeddings generated:", len(vectors))

client = QdrantClient(path="qdrant_data")

# Create or replace the FAQ collection
if client.collection_exists("faqs"):
    client.delete_collection("faqs")

client.create_collection(
    collection_name="faqs",
    vectors_config=models.VectorParams(
        size=model.get_sentence_embedding_dimension(),
        distance=models.Distance.COSINE
    )
)

points = []

for faq, vector in zip(faqs, vectors):
    points.append(
        models.PointStruct(
            id=faq["id"],
            vector=vector.tolist(),
            payload={
                "question": faq["question"],
                "answer": faq["answer"]
            }
        )
    )

print("Storing FAQs in Qdrant...")

client.upsert(
    collection_name="faqs",
    points=points
)

info = client.get_collection("faqs")

print("Total stored FAQs:", info.points_count)
print("FAQ embeddings stored successfully!")

client.close()
