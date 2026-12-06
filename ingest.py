import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_chunk_pdf(file_path: str):
  loader = PyMuPDFLoader(file_path)
  pages = loader.load()

  splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
  chunks = splitter.split_documents(pages)

  for chunk in chunks:
    chunk.metadata["page"] = chunk.metadata.get("page", 0) + 1
    chunk.metadata["source"] = os.path.basename(file_path)

  return chunks


if __name__ == "__main__":
  chunks = load_and_chunk_pdf("sample.pdf")
  print(f"Total chunks created: {len(chunks)}\n")
  print("--- Sample Chunk 1 ---")
  print(f"Metadata: {chunks[0].metadata}")
  print(f"Text preview: {chunks[0].page_content[:200]}...")
