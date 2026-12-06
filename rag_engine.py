import os
import uuid
from dotenv import load_dotenv
from ingest import load_and_chunk_pdf
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def build_rag_chain(pdf_paths: list[str], provider: str = "ollama"):
  if not pdf_paths:
    return None

  per_file_pipelines = []
  for path in pdf_paths:
    if not os.path.exists(path):
      continue
    chunks = load_and_chunk_pdf(path)
    if not chunks:
      continue

    collection_name = f"rag_{uuid.uuid4().hex[:8]}"
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )
    v_ret = vectorstore.as_retriever(search_kwargs={"k": 2})

    b_ret = BM25Retriever.from_documents(chunks)
    b_ret.k = 2

    hybrid = EnsembleRetriever(retrievers=[v_ret, b_ret], weights=[0.5, 0.5])
    per_file_pipelines.append((vectorstore, hybrid))

  if not per_file_pipelines:
    return None

  if provider == "ollama":
    llm = ChatOllama(model="llama3.2:1b", temperature=0)
  else:
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

  prompt = ChatPromptTemplate.from_template("""
    Use ONLY the context below to answer the user's question in 1-3 simple sentences.
    - Answer ONLY what is asked. Ignore unrelated facts in the context.
    - If different files state different values, mention both with their file names and page numbers.
    - Cite sources as [Source: file_name, Page number].
    - If the answer is not in the context, reply ONLY with: I cannot find this information in the provided document.

    Context:
    {context}

    Question: {question}
    Answer:
    """)

  def ask_question(question: str):
    docs = []
    has_relevant_match = False

    for vectorstore, hybrid in per_file_pipelines:
      scored_docs = vectorstore.similarity_search_with_score(question, k=1)
      if scored_docs and scored_docs[0][1] < 1.35:
        has_relevant_match = True
        docs.extend(hybrid.invoke(question)[:2])

    # Retrieval Guardrail: Reject out-of-document questions before calling LLM
    if not has_relevant_match or not docs:
      return "I cannot find this information in the provided document.", []

    formatted_context = "\n\n".join([
        f"[Source: {d.metadata['source']}, Page"
        f" {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    ])

    messages = prompt.format_messages(
        context=formatted_context, question=question
    )
    response = llm.invoke(messages)

    content = response.content
    if isinstance(content, list):
      clean_text = "".join(
          block.get("text", "") for block in content if isinstance(block, dict)
      )
    else:
      clean_text = str(content)

    return clean_text, docs

  return ask_question
