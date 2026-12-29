from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "How do I reset my password?",
    "I forgot my login password."
]

embeddings = model.encode(sentences, convert_to_tensor=True)

score = cos_sim(embeddings[0], embeddings[1])

print("Cosine similarity:", round(score.item(), 4))