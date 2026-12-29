
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(path="qdrant_data")

test_questions = [
    ("I forgot my login password", 1),
    ("I want to sign up", 2),
    ("How can I edit my email?", 3),
    ("I need help from your team", 4),
    ("Please close my account", 5),
    ("Where is my package now?", 6),
    ("Can I pay with a card?", 7),
    ("I don't want my order anymore", 8),
    ("How can I get my money back?", 9),
    ("I need to edit my profile information", 10)
]

hits = 0
total = len(test_questions)

for question, expected_id in test_questions:

    query_vector = model.encode(
        question,
        normalize_embeddings=True
    )

    results = client.query_points(
        collection_name="faqs",
        query=query_vector.tolist(),
        limit=3
    ).points

    found_ids = [int(result.id) for result in results]

    success = expected_id in found_ids

    if success:
        hits += 1

    print("\nQuestion:", question)
    print("Expected ID:", expected_id)
    print("Retrieved IDs:", found_ids)
    print("Hit:", success)

hit_rate = (hits / total) * 100

print("\n-------------------------")
print("Total questions:", total)
print("Successful hits:", hits)
print("Hit-rate@3:", round(hit_rate, 2), "%")
print("-------------------------")

client.close()
