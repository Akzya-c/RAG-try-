from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Our documents
documents = [
    "RAG retrieves information from documents.",
    "RAG uses embeddings to find relevant information.",
    "React is used to build user interfaces."
]

# 3. User question
question = "What is RAG?"

# 4. Convert documents into embeddings
document_embeddings = model.encode(documents)

# 5. Convert question into an embedding
question_embedding = model.encode(question)

# 6. Compare question with all documents
scores = cosine_similarity(
    [question_embedding],
    document_embeddings
)

# 7. Print the results
print("Question:", question)
print("Similarity scores:", scores)

# 8. Find the most similar document
best_index = scores[0].argmax()

print("Best matching document:")
print(documents[best_index])