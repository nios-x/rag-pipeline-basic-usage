from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from pathlib import Path

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

class MinimalRAG:
    def __init__(self):
        self.chunks = None
        self.vector_store = None

    def vectorizePDF(self, directory):                
        # load pdf
        pdf_path = Path(__file__).parent / directory
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        # text splittings
        text_splitter = RecursiveCharacterTextSplitter(chunk_size = 800, chunk_overlap=200)
        self.chunks = text_splitter.split_documents(docs)
    
        # sentences = [chunk.page_content for chunk in chunks]
        # from sentence_transformers import SentenceTransformer
        # model = SentenceTransformer("all-MiniLM-L6-v2")
        # embeddings = model.encode(sentences)
        # print(embeddings)

    def store(self):
        if not self.chunks: 
            return
        self.vector_store = QdrantVectorStore.from_documents(
            documents=self.chunks,
            embedding=embedding_model,
            url="http://localhost:6333",
            collection_name="transformer_paper"
        )
        print(self.vector_store)

    def ask(self, query):
        if not self.vector_store:
            self.vector_store = QdrantVectorStore.from_existing_collection(
                embedding=embedding_model,
                url="http://localhost:6333",
                collection_name="transformer_paper"
            )
        results = self.vector_store.similarity_search(query, k=3)

        for r in results:
            print("\n--- Result ---\n")
            print(r.page_content)


rag = MinimalRAG()
# rag.vectorizePDF("transformerpaper.pdf")
# rag.store()


rag.ask("What is the Transformer architecture?")
rag.ask("What is attention mechanism?")
rag.ask("Why is self attention used?")
rag.ask("What problem does the transformer solve?")
rag.ask("How does the transformer differ from RNNs?")

