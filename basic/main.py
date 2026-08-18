from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Our documents
documents = [
    "Python is a programming language.",
    "RAG retrieves relevant information and gives it to an LLM.",
    "React is used to build user interfaces."
]

# User question
question = "What is RAG?"

# Convert documents into embeddings
document_embeddings = model.encode(documents)

# Convert question into an embedding
question_embedding = model.encode(question)

print("Question:", question)
print("Number of document embeddings:", len(document_embeddings))
print("Question embedding size:", len(question_embedding))