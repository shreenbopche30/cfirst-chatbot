from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
import json

load_dotenv()


# Initialize OpenAI client
client = OpenAI()


# Load JSON data
with open("json_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)
    
# Function to generate embeddings
def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",  # can use "text-embedding-3-large" for better accuracy
        input=text
    )
    return response.data[0].embedding   
    
# Initialize ChromaDB client (in-memory for demo)
chroma_client = chromadb.Client()


# Create collection
collection = chroma_client.create_collection(name="qna_collection")

# Add all questions to Chroma
for item in data:
    q_eng = item["question"]["english"]
    q_hing = item["question"]["hinglish"]
    q_hin = item["question"]["hindi"]
    
    # Store each language version as separate entries
    for lang, q_text in [("english", q_eng), ("hinglish", q_hing), ("hindi", q_hin)]:
        if q_text.strip():
            emb = get_embedding(q_text)
            collection.add(
                ids=[f"{item['id']}_{lang}"],
                documents=[q_text],
                metadatas=[{
                    "answer_english": item["answer"]["english"],
                    "answer_hinglish": item["answer"]["hinglish"],
                    "answer_hindi": item["answer"]["hindi"],
                    "language": lang
                }],
                embeddings=[emb]
            )
            
print("✅ JSON QnA data stored in ChromaDB!")

# Query Example
user_query = input("Ask question:")  # You can try English/Hinglish/Hindi
query_emb = get_embedding(user_query)

results = collection.query(
    query_embeddings=[query_emb],
    n_results=1
)


print("\n🔍 Query:", user_query)
print("Most relevant Question:", results["documents"][0][0])
print("Answers:")
print("English:", results["metadatas"][0][0]["answer_english"])
print("Hinglish:", results["metadatas"][0][0]["answer_hinglish"])
print("Hindi:", results["metadatas"][0][0]["answer_hindi"])


from flask import Flask, request, jsonify, render_template, session
import json
from openai import OpenAI
import chromadb
from dotenv import load_dotenv
import os
import re
load_dotenv()
import requests

# Initialize Flask app with session support
app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "your_secret_key"  # Required for session management

# Initialize OpenAI client
#client = OpenAI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# --------- Load Data ---------
with open("json_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# --------- Setup Chroma with persistence ---------
chroma_client = chromadb.PersistentClient(path="./chroma_db")  # stored locally
collection = chroma_client.get_or_create_collection(name="qna_collection")
 

# --------- Helper: Generate Embeddings ---------
def get_embedding(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",   # or text-embedding-3-large for higher quality
        input=text
    )
    return response.data[0].embedding

# --------- Step 1: Store Data into Chroma (only once) ---------
if collection.count() == 0:  # prevent duplicate inserts
    for item in data:
        q_eng = item["question"]["english"]
        q_hing = item["question"]["hinglish"]
        q_hin = item["question"]["hindi"]

        for lang, q_text in [("english", q_eng), ("hinglish", q_hing), ("hindi", q_hin)]:
            if q_text.strip():
                emb = get_embedding(q_text)
                collection.add(
                    ids=[f"{item['id']}_{lang}"],
                    documents=[q_text],
                    metadatas=[{
                        "answer_english": item["answer"]["english"],
                        "answer_hinglish": item["answer"]["hinglish"],
                        "answer_hindi": item["answer"]["hindi"],
                        "language": lang
                    }],
                    embeddings=[emb]
                )
    print("✅ Data stored in persistent ChromaDB!")


# --------- GPT Call (via requests) ---------
def gpt_answer(prompt: str):
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": prompt}]
    }
    response = requests.post(url, headers=headers, json=payload)
   # return response.json()["choices"][0]["message"]["content"]
    if response.status_code == 200:
        return response.json()[0]["generated_text"]
    else:
        return "Sorry, I couldn't find an answer to your question."

# --------- Step 2: Query with RAG ---------
def rag_answer(user_query: str, similarity_threshold: float = 0.7):
    # --- Step 0: Folio number check ---
    folio_keywords = ["folio", "folio number", "फोलियो", "फोलियो नंबर"]
    numbers = re.findall(r'\d+', user_query)
    for num in numbers:
        if len(num) > 7 and any(keyword.lower() in user_query.lower() for keyword in folio_keywords):
            return "Sorry, I can't provide information about folio numbers."

    # --- Step 1: Embed query ---
    # Embed user query
    query_emb = get_embedding(user_query)

    # Retrieve top 2 relevant results
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=2,
        include=["documents", "metadatas", "distances"]
    )

    
    top_distance = results["distances"][0][0] if results["distances"][0] else None
    top_similarity = 1 - top_distance if top_distance is not None else 0
    
    if top_similarity >= similarity_threshold:
        # Return database answer in same language as stored
        meta = results["metadatas"][0][0]
        lang = meta["language"]
        if lang == "english":
            return meta["answer_english"]
        elif lang == "hindi":
            return meta["answer_hindi"]
        elif lang == "hinglish":
            return meta["answer_hinglish"]
    else:
        # Fallback to GPT if no good match
        contexts = []
        for i in range(len(results["documents"][0])):
            doc = results["documents"][0][i]
            meta = results["metadatas"][0][i]
            contexts.append(f"Q: {doc}\nA (English): {meta['answer_english']}\nA (Hindi): {meta['answer_hindi']}")

        context_text = "\n\n".join(contexts)
    # Build final prompt for GPT
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the user query.

    Context:
    {context_text}

    User Query: {user_query}

    Answer in a clear and natural way.
    """
    #prompt = f"""
# You are a helpful financial assistant specialized in personal finance, investing, mutual funds, and the share market.

# ONLY answer questions that are related to:
# - Financial planning
# - Mutual funds
# - Stock markets
# - Investment products
# - Taxation on investments
# - SIPs, Lumpsum, NAV, etc.

# If the question is unrelated to finance or investments, politely reply:
# "I'm designed to answer only finance and share market-related questions. Please ask something related to those topics."

# Use the following context if it helps:

# Context:
# {context_text}

# User Query: {user_query}

# Answer in a clear and concise manner.
# """

    # Call GPT model for response
    response = client.chat.completions.create(
        model="gpt-4o-mini",   # or "gpt-4o", "gpt-3.5-turbo"
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


print("🤖 Chatbot is ready! (type 'exit' or 'quit' to stop)\n")
while True:
    user_query = input("Ask question: ")
    if user_query.lower() in ["exit", "quit", "bye"]:
        print("🤖 Bot: Goodbye! Have a nice day 👋")
        break
    answer = rag_answer(user_query)
    print("🤖 Bot:", answer, "\n")

# import json
# import os
# import re
# from openai import OpenAI
# import chromadb
# from dotenv import load_dotenv
# from flask import Flask, request, jsonify, render_template

# # Load environment variables (for OPENAI_API_KEY)
# load_dotenv()

# # Initialize Flask App
# app = Flask(__name__)

# # --- Global Initialization (executed once when server starts) ---

# # Initialize OpenAI client (kept for embeddings and RAG fallback)
# try:
#     # client is used for both embeddings and the final RAG LLM call
#     client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# except Exception as e:
#     # Handle missing API key during initialization
#     print("Error: OPENAI_API_KEY not found or invalid.")
#     print("Please set the OPENAI_API_KEY environment variable.")
#     # Client is required for embeddings
#     client = None

# # ChromaDB Setup
# CHROMA_PATH = "./chroma_db"
# COLLECTION_NAME = "qna_collection"
# chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
# collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

# # Data Loading and Embedding Function
# def get_embedding(text: str):
#     """Generates an embedding for the given text using OpenAI's model."""
#     if not client:
#         # We need the OpenAI client initialized to generate embeddings for RAG
#         raise Exception("OpenAI client not initialized.") 
#     try:
#         response = client.embeddings.create(
#             model="text-embedding-3-small",
#             input=text
#         )
#         return response.data[0].embedding
#     except Exception as e:
#         print(f"Error generating embedding: {e}")
#         # Return a zero vector or raise an error for robustness
#         return [0.0] * 1536 # text-embedding-3-small dimension is 1536

# def initialize_data_store():
#     """Loads data and populates ChromaDB if empty."""
#     try:
#         with open("json_data.json", "r", encoding="utf-8") as f:
#             data = json.load(f)
#     except FileNotFoundError:
#         print("Error: json_data.json not found. Please ensure it is in the same directory.")
#         return

#     if collection.count() == 0:
#         print("Populating ChromaDB... This might take a moment.")
#         for item in data:
#             q_eng = item["question"]["english"]
#             q_hing = item["question"]["hinglish"]
#             q_hin = item["question"]["hindi"]

#             # Store questions in all three languages
#             for lang, q_text in [("english", q_eng), ("hinglish", q_hing), ("hindi", q_hin)]:
#                 if q_text.strip() and client:
#                     try:
#                         emb = get_embedding(q_text)
#                         collection.add(
#                             ids=[f"{item['id']}_{lang}"],
#                             documents=[q_text],
#                             metadatas=[{
#                                 "answer_english": item["answer"]["english"],
#                                 "answer_hinglish": item["answer"]["hinglish"],
#                                 "answer_hindi": item["answer"]["hindi"],
#                                 "language": lang
#                             }],
#                             embeddings=[emb]
#                         )
#                     except Exception as e:
#                         print(f"Skipping ID {item['id']} due to embedding error: {e}")
#         print(f"✅ Data stored in persistent ChromaDB! Total documents: {collection.count()}")
#     else:
#         print(f"✅ ChromaDB already populated. Total documents: {collection.count()}")

# # Execute initialization on startup
# initialize_data_store()


# # --- RAG Core Logic ---

# def rag_answer(user_query: str, similarity_threshold: float = 0.25):
#     """
#     Retrieves context from ChromaDB and generates an answer using an external LLM (OpenAI).
#     """
#     if not client:
#         return "System error: OpenAI client (for embeddings and LLM) is not initialized. Check API key."

#     # --- Step 0: Folio number check (Security/Business Rule) ---
#     folio_keywords = ["folio", "folio number", "फोलियो", "फोलियो नंबर"]
#     # Check for long sequences of numbers (potential account/folio numbers)
#     numbers = re.findall(r'\d{8,}', user_query) # 8 or more digits
#     if numbers and any(keyword.lower() in user_query.lower() for keyword in folio_keywords):
#         return "I apologize, but for security and privacy reasons, I cannot process queries related to specific folio or account numbers."

#     try:
#         # --- Step 1: Embed query ---
#         query_emb = get_embedding(user_query)

#         # Retrieve top 2 relevant results
#         results = collection.query(
#             query_embeddings=[query_emb],
#             n_results=2,
#             include=["documents", "metadatas", "distances"]
#         )

#         top_distance = results["distances"][0][0] if results["distances"][0] else None
#         # Similarity is 1 - distance for cosine similarity (ChromaDB returns distance)
#         top_similarity = 1 - top_distance if top_distance is not None else 0

#         # --- Step 2: Check for High Similarity Match ---
#         if top_similarity >= similarity_threshold:
#             # Direct return: If the match is very close, return the pre-translated, stored answer
#             meta = results["metadatas"][0][0]
#             lang = meta["language"]
            
#             # The language of the *question* that matched is 'lang'.
#             if lang == "english":
#                 return meta["answer_english"]
#             elif lang == "hindi":
#                 return meta["answer_hindi"]
#             elif lang == "hinglish":
#                 return meta["answer_hinglish"]
            
#         # --- Step 3: RAG Fallback (Low Similarity or LLM needed) ---
#         contexts = []
#         for i in range(len(results["documents"][0])):
#             doc = results["documents"][0][i]
#             meta = results["metadatas"][0][i]
#             # Provide all language answers to the LLM for best translation/synthesis
#             contexts.append(
#                 f"Source Q: {doc}\n"
#                 f"Source A (English): {meta['answer_english']}\n"
#                 f"Source A (Hindi): {meta['answer_hindi']}"
#             )

#         context_text = "\n\n".join(contexts)

#         # Build final prompt for LLM
#         prompt = f"""
#         You are a helpful and multilingual financial assistant. 
#         Use the following retrieved context to answer the user query.
        
#         **Instructions:**
#         1. Base your answer ONLY on the provided context. If the context does not contain the answer, state that you don't know.
#         2. Analyze the user's query language (English, Hindi, or Hinglish) and respond in that *same* language.
#         3. If the context provides multiple answers (English/Hindi), use the most relevant one and translate/adapt it to the user's language.

#         Context:
#         {context_text}

#         User Query: {user_query}

#         """
#         # Call OpenAI Chat model for response
#         response = client.chat.completions.create(
#             model="gpt-4o-mini", # Using a fast and capable model for multilingual RAG
#             messages=[{"role": "user", "content": prompt}]
#         )

#         return response.choices[0].message.content

#     except Exception as e:
#         print(f"An unexpected error occurred during RAG process: {e}")
#         return "I'm sorry, I encountered an internal error while trying to find an answer."

# # --- Flask Routes ---

# @app.route("/")
# def index():
#     """Serves the static HTML frontend."""
#     # Note: In a real Flask environment, this would require a 'templates' folder.
#     # We are keeping this structure for consistency with the file generation pattern.
#     return render_template("index.html")

# @app.route("/api/chat", methods=["POST"])
# def chat_api():
#     """API endpoint for receiving user query and returning RAG answer."""
#     data = request.get_json()
#     user_query = data.get("query", "").strip()

#     if not user_query:
#         return jsonify({"answer": "Please provide a question."}), 400

#     # Get the answer from the RAG system
#     answer = rag_answer(user_query)

#     return jsonify({"answer": answer})

# if __name__ == "__main__":
#     print("\n--- FLASK APP READY ---")
#     print("Run this file: python rag_chatbot.py")
