import os
import shutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from rag_engine import build_rag_chain

app = FastAPI(title="Agentic RAG Document Assistant API")

UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ask_fn = None
current_provider = "ollama"


def refresh_rag_index(provider: str = "ollama"):
  global ask_fn, current_provider
  current_provider = provider
  pdf_files = [
      os.path.join(UPLOAD_DIR, f)
      for f in sorted(os.listdir(UPLOAD_DIR))
      if f.endswith(".pdf")
  ]
  ask_fn = build_rag_chain(pdf_files, provider=provider) if pdf_files else None


# Auto-load existing PDFs on server startup
refresh_rag_index(provider="ollama")


class QueryRequest(BaseModel):
  question: str


@app.get("/files")
async def list_files():
  files = [f for f in sorted(os.listdir(UPLOAD_DIR)) if f.endswith(".pdf")]
  return {"files": files, "provider": current_provider}


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...), provider: str = Form("ollama")
):
  if not file.filename.endswith(".pdf"):
    raise HTTPException(
        status_code=400, detail="Only PDF files are supported."
    )

  file_path = os.path.join(UPLOAD_DIR, file.filename)

  # Duplicate check
  if os.path.exists(file_path):
    raise HTTPException(
        status_code=409,
        detail=(
            f"File '{file.filename}' already exists! Delete it first if you"
            " want to replace it."
        ),
    )

  with open(file_path, "wb") as buffer:
    shutil.copyfileobj(file.file, buffer)

  refresh_rag_index(provider=provider)
  return {
      "message": f"'{file.filename}' added & indexed using {provider.upper()}!"
  }


@app.delete("/files/{filename}")
async def delete_file(filename: str, provider: str = "ollama"):
  file_path = os.path.join(UPLOAD_DIR, filename)
  if not os.path.exists(file_path):
    raise HTTPException(status_code=404, detail="File not found.")

  os.remove(file_path)
  refresh_rag_index(provider=provider)
  return {"message": f"'{filename}' deleted and knowledge base updated!"}


@app.post("/ask")
async def ask_question(request: QueryRequest):
  if ask_fn is None:
    raise HTTPException(
        status_code=400, detail="No PDFs indexed. Please upload a PDF first."
    )

  answer, docs = ask_fn(request.question)
  sources = [
      {
          "source": d.metadata.get("source"),
          "page": d.metadata.get("page"),
          "snippet": d.page_content[:150] + "...",
      }
      for d in docs
  ]
  return {"answer": answer, "sources": sources}
