# from llama_index.llms.llama_cpp import LlamaCPP
# from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
# from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# from llama_index.core import Settings
# import gradio as gr
# # 1. LLM backend (llama.cpp)
# Settings.llm = LlamaCPP(
#     model_path="models/nb-llama-3.1-8b-instruct-q4_k_m.gguf",
#     temperature=0.2,
#     max_new_tokens=512,
#     context_window=4096,
#     model_kwargs={"n_threads": 6},
# )

# # 2. Embedding model
# Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2",device="cpu")

# # 3. Load documents
# docs = SimpleDirectoryReader("data").load_data()

# # 4. Build vector store index
# index = VectorStoreIndex.from_documents(
#     docs,
#     llm=Settings.llm,
#     embed_model=Settings.embed_model,
# )

# # 5. Create retriever + query engine
# query_engine = index.as_query_engine()

# ## 6. Ask a question
# #response = query_engine.query("What is the supreme law of the land?")
# #print(response)


# # 5. Gradio chat function

# # 6. Gradio UI
# def respond(message, history):
#     # message is a dict: {"role": "user", "content": "..."} when type="messages"
#     user_text = message["content"] if isinstance(message, dict) else message
#     answer = query_engine.query(user_text)

#     # history is a list[dict]; we must append messages ourselves
#     history = history or []
#     history.append({"role": "user", "content": user_text})
#     history.append({"role": "assistant", "content": str(answer)})

#     # First return value is the *new message input*, second is updated history
#     return "", history

# with gr.Blocks() as demo:
#     gr.Markdown("# Local RAG Chatbot (llama.cpp + MiniLM)")
#     chatbot = gr.Chatbot(type="messages")
#     msg = gr.Textbox(label="Ask something")

#     msg.submit(respond, [msg, chatbot], [msg, chatbot])

# if __name__ == "__main__":
#     demo.launch()




import gradio as gr
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.llama_cpp import LlamaCPP
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# --------- 1. Models (built once) ---------

# Embeddings on CPU
embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    device="cpu",
)

# Local LLM (llama.cpp)
llm = LlamaCPP(
    model_path="models/nb-llama-3.1-8b-instruct-q4_k_m.gguf",  # <- change this
    temperature=0.1,
    max_new_tokens=512,
    context_window=4096,
    model_kwargs={"n_threads": 6},
)

Settings.llm = llm
Settings.embed_model = embed_model

# --------- 2. Index (built once) ---------

# Make sure ./docs exists and has at least one text file
documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()

# --------- 3. Gradio handler ---------

# def rag_reply(message, history):
#     # message: str, history: list (ignored here, but available)
#     try:
#         response = query_engine.query(message)
#         return str(response)
#     except Exception as e:
#         # Helps debug instead of spinning forever
#         print("Error during query:", e)
#         return f"Error: {e}"

# demo = gr.ChatInterface(
#     fn=rag_reply,
#     title="Local RAG Chatbot (llama.cpp + MiniLM)",
# )

# if __name__ == "__main__":
#     demo.launch()

# Global index (updated on upload)
import os
print(f"Gradio version: {gr.__version__}") 
index = None

def upload_files(files):
    global index
    os.makedirs("uploaded", exist_ok=True)
    for file in files:
        path = f"uploaded/{os.path.basename(file.name)}"
        os.system(f"cp '{file.name}' '{path}'")
    documents = SimpleDirectoryReader("uploaded").load_data()
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
    return "Files uploaded and indexed! Ready to chat."

def respond(message, history):
    global index
    
    if index is None:
        return "Please upload files first!"
    
    query_engine = index.as_query_engine(llm=llm, embed_model=embed_model, streaming=True)
    response = query_engine.query(message)
    
    bot_message = ""
    for token in response.response_gen:
        bot_message += token
        yield bot_message

with gr.Blocks(title="Day 5: Local 70B RAG Chat") as demo:
    gr.Markdown("# Day 5/30 — Local 70B RAG Chat with Gradio")
    gr.Markdown("Upload PDFs/text → Ask questions → 70B streams answers (100% local)")
    
    with gr.Row():
        file_upload = gr.File(label="Upload PDFs/Text Files", file_count="multiple")
        upload_btn = gr.Button("Index Files")
    status = gr.Textbox(label="Status", value="No files uploaded yet")
    upload_btn.click(upload_files, inputs=file_upload, outputs=status)
    
    gr.ChatInterface(
        respond,
        chatbot=gr.Chatbot(height=600),
        textbox=gr.Textbox(label="Ask a question about your documents"),
    )

demo.queue()
demo.launch(server_name="0.0.0.0", server_port=7860)