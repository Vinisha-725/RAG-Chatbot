import os
import fitz  # PyMuPDF
from dotenv import load_dotenv

# Modern LangChain Import Architecture
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS  # Handled via langchain-community + faiss-cpu packages
from langchain_google_genai import ChatGoogleGenerativeAI

# ----------------------------
# Load API Key
# ----------------------------
load_dotenv()

if not os.environ.get("GOOGLE_API_KEY"):
    print("Warning: GOOGLE_API_KEY not found in environment or .env file.")

# ----------------------------
# Load PDF
# ----------------------------
pdf_path = input("Enter PDF path: ").strip()

try:
    doc = fitz.open(pdf_path)
except Exception as e:
    print(f"Error opening PDF: {e}")
    exit()

pages = []

for page_num in range(len(doc)):
    page = doc.load_page(page_num)
    text = page.get_text()
    
    if text.strip():  # Only add pages that actually contain text
        pages.append({
            "page": page_num + 1,
            "text": text
        })

print(f"\nLoaded {len(pages)} pages containing text.")

# ----------------------------
# Split Text
# ----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

documents = []

# Cleaner structure: Split and build Documents simultaneously
for page in pages:
    splits = splitter.split_text(page["text"])
    for chunk in splits:
        documents.append(
            Document(
                page_content=chunk,
                metadata={"page": page["page"]}
            )
        )

# ----------------------------
# Embeddings & Vector Store
# ----------------------------
print("Creating embeddings and building vector index (this may take a moment)...")

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Builds the FAISS vector database in memory
vector_db = FAISS.from_documents(
    documents,
    embedding
)

retriever = vector_db.as_retriever(
    search_kwargs={"k": 3}
)

print("Knowledge base ready!")

# ----------------------------
# LLM Initialization
# ----------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# ----------------------------
# Chat Loop
# ----------------------------
print("\n==============================")
print(" COMPANY POLICY CHATBOT")
print("==============================")
print("Type 'exit' to quit.\n")

while True:
    question = input("Ask a question: ").strip()

    if not question:
        continue

    if question.lower() == "exit":
        print("Goodbye!")
        break

    # Using the modern .invoke() framework syntax
    docs = retriever.invoke(question)

    if not docs:
        print("\nNo relevant information found.\n")
        continue

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
You are a company policy assistant.

Answer ONLY using the context provided below.
If the answer cannot be found in the context,
respond with exactly: "I couldn't find that information in the uploaded PDF."

Context:
{context}

Question:
{question}

Answer:
"""

    try:
        response = llm.invoke(prompt)
        print("\nAnswer:")
        print(response.content)

        # Gather uniquely identified pages for reference
        pages_referenced = sorted(
            set(doc.metadata["page"] for doc in docs)
        )

        print("\nSource:")
        for page in pages_referenced:
            print(f"Page {page}")
            
    except Exception as e:
        print(f"\nAn error occurred while generating the answer: {e}")

    print("-" * 50)
