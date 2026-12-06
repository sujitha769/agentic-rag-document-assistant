import os
import shutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from rag_engine import build_rag_chain

app = FastAPI(title="Agentic RAG Document Assistant API")

ask_fn = None
UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class QueryRequest(BaseModel):
  question: str


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...), provider: str = Form("gemini")
):
  global ask_fn
  if not file.filename.endswith(".pdf"):
    raise HTTPException(
        status_code=400, detail="Only PDF files are supported."
    )

  file_path = os.path.join(UPLOAD_DIR, file.filename)
  with open(file_path, "wb") as buffer:
    shutil.copyfileobj(file.file, buffer)

  ask_fn = build_rag_chain(file_path, provider=provider)
  return {
      "message": f"'{file.filename}' processed using {provider.upper()}!",
      "filename": file.filename,
  }


@app.post("/ask")
async def ask_question(request: QueryRequest):
  global ask_fn
  if ask_fn is None:
    raise HTTPException(status_code=400, detail="Please upload a PDF first.")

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
