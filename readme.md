# 📄 Minimal RAG with LangChain + Qdrant

A **minimal Retrieval-Augmented Generation (RAG) pipeline** that loads a PDF, splits it into chunks, generates embeddings using HuggingFace models, stores them in **Qdrant**, and retrieves the most relevant chunks for a query.

This project demonstrates the **core idea behind RAG systems** in a simple and understandable way.

---

# 🚀 Features

* 📥 Load PDF documents
* ✂️ Split text into manageable chunks
* 🧠 Generate embeddings using HuggingFace
* 🗂 Store embeddings in Qdrant Vector Database
* 🔎 Perform semantic search on the stored documents
* ⚡ Minimal and beginner-friendly implementation

---

# 🧠 How RAG Works (Simple Flow)

```
PDF → Text Chunks → Embeddings → Vector Database → Query → Similar Chunks
```

1. A PDF is loaded.
2. The text is split into chunks.
3. Each chunk is converted into vector embeddings.
4. Embeddings are stored in **Qdrant**.
5. When a query is asked, the system finds the **most similar chunks**.

---

# 📦 Tech Stack

* **LangChain**
* **HuggingFace Embeddings**
* **Qdrant Vector Database**
* **Sentence Transformers**
* **Python**

---

# 📂 Project Structure

```
.
├── rag.py
├── transformerpaper.pdf
└── README.md
```

---

# ⚙️ Installation

## 1️⃣ Clone the repository

```bash
git clone https://github.com/yourusername/minimal-rag
cd minimal-rag
```

---

## 2️⃣ Install dependencies

```bash
pip install langchain langchain-community langchain-text-splitters langchain-qdrant sentence-transformers qdrant-client
```

---

## 3️⃣ Run Qdrant

Using Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Qdrant will start at:

```
http://localhost:6333
```

---

# 📜 Code Overview

## Import Dependencies

```python
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from pathlib import Path
```

---

## Embedding Model

```python
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

This model converts text into **vector embeddings** used for similarity search.

---

## MinimalRAG Class

### Initialize

```python
class MinimalRAG:
    def __init__(self):
        self.chunks = None
        self.vector_store = None
```

Stores document chunks and vector database reference.

---

### Vectorize PDF

```python
def vectorizePDF(self, directory):
```

Steps:

1. Load the PDF
2. Split text into chunks
3. Prepare them for embedding

Chunk configuration:

```
chunk_size = 800
chunk_overlap = 200
```

Overlap preserves **context between chunks**.

---

### Store Embeddings

```python
def store(self):
```

Stores document embeddings inside **Qdrant**.

Collection name:

```
transformer_paper
```

---

### Ask Questions

```python
def ask(self, query):
```

Performs **semantic similarity search** and returns the most relevant chunks.

Example:

```python
results = self.vector_store.similarity_search(query, k=3)
```

Returns **top 3 relevant sections** from the document.

---

# ▶️ Usage

## Step 1 — Vectorize the PDF

```python
rag.vectorizePDF("transformerpaper.pdf")
```

---

## Step 2 — Store in Qdrant

```python
rag.store()
```

---

## Step 3 — Ask Questions

```python
rag.ask("What is the Transformer architecture?")
rag.ask("What is attention mechanism?")
rag.ask("Why is self attention used?")
rag.ask("What problem does the transformer solve?")
rag.ask("How does the transformer differ from RNNs?")
```

---

# 📊 Example Output

```
--- Result ---

The Transformer architecture replaces recurrent and convolutional layers
with attention mechanisms...
```

---

# 🧩 Future Improvements

* Add **LLM generation (Gemini / OpenAI / Llama)**
* Add **streamlit UI**
* Support **multiple PDFs**
* Add **metadata filtering**
* Implement **hybrid search**

---

# 🎯 Learning Purpose

This project helps understand:

* RAG architecture
* Vector databases
* Semantic search
* Embeddings
* LangChain pipelines

---

# 📚 References

* LangChain Documentation
* HuggingFace Sentence Transformers
* Qdrant Vector Database

---

# 👨‍💻 Author

**Soumya Jaiswal**

* GitHub: https://github.com/nios-x

---

⭐ If you found this helpful, consider giving the repo a star!
