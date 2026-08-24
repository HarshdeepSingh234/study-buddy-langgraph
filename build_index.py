from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# Load PDF
import os

pdf_folder = "sample_notes"

documents = []

for filename in os.listdir(pdf_folder):

    if filename.endswith(".pdf"):

        pdf_path = os.path.join(
            pdf_folder,
            filename
        )

        reader = PdfReader(pdf_path)

        for page_num, page in enumerate(reader.pages):

            page_text = page.extract_text()

            if page_text:

                documents.append(
                    {
                        "content": page_text,
                        "page": page_num + 1,
                        "source": filename
                    }
                )

print("PDF Loaded")

# Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = []

for doc in documents:

    split_chunks = splitter.split_text(
        doc["content"]
    )

    for chunk in split_chunks:

        chunks.append(
            {
                "content": chunk,
                "page": doc["page"],
                "source": doc["source"]
            }
        )

print(f"Chunks Created: {len(chunks)}")
for chunk in chunks:
    if chunk["page"] == 16:
        print("\nPAGE 16 CHUNK")
        print("="*50)
        print(chunk["content"])

# Embedding Model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = model.encode(
    [
        chunk["content"]
        for chunk in chunks
    ]
)

embeddings = np.array(
    embeddings
).astype("float32")

# Create FAISS
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(embeddings)

print("Vectors Stored:", index.ntotal)

# Save Index
faiss.write_index(
    index,
    "study_index.faiss"
)

# Save Chunks
with open(
    "chunks.pkl",
    "wb"
) as f:
    pickle.dump(chunks, f)

print("Knowledge Base Created Successfully")