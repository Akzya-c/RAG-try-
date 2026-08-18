# Our knowledge
documents = [
    "Python is a programming language.",
    "RAG retrieves relevant information and gives it to an LLM.",
    "React is used to build user interfaces."
]

# User's question
question = "What is RAG?"

# Simple retrieval
for document in documents:
    if "RAG" in document:
        context = document
        break

# This is what we would give to the LLM
print("Question:", question)
print("Retrieved context:", context)