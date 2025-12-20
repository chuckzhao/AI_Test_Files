from llama_index.llms.llama_cpp import LlamaCPP
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings

# 1. LLM backend (llama.cpp)
Settings.llm = LlamaCPP(
    model_path="models/nb-llama-3.1-8b-instruct-q4_k_m.gguf",
    temperature=0.2,
    max_new_tokens=512,
    context_window=4096,
)

# 2. Embedding model
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2",device="cpu")

# 3. Load documents
docs = SimpleDirectoryReader("data").load_data()

# 4. Build vector store index
index = VectorStoreIndex.from_documents(
    docs,
    llm=Settings.llm,
    embed_model=Settings.embed_model,
)

# 5. Create retriever + query engine
query_engine = index.as_query_engine()

# 6. Ask a question
response = query_engine.query("What is the supreme law of the land?")
print(response)
