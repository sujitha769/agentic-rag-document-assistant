import os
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


def build_rag_chain(pdf_path: str, provider: str = "gemini"):
  chunks = load_and_chunk_pdf(pdf_path)

  vectorstore = Chroma.from_documents(
      documents=chunks,
      embedding=embeddings,
      persist_directory="./chroma_db",
  )
  vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

  bm25_retriever = BM25Retriever.from_documents(chunks)
  bm25_retriever.k = 2

  hybrid_retriever = EnsembleRetriever(
      retrievers=[vector_retriever, bm25_retriever], weights=[0.5, 0.5]
  )

  # Select Cloud Gemini OR Local Private Ollama LLM
  if provider == "ollama":
    llm = ChatOllama(model="llama3.2:1b", temperature=0)
  else:
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

  prompt = ChatPromptTemplate.from_template("""
    You are a strict document assistant. Answer the question using ONLY the context below.
    For every fact you state, you MUST cite the exact source and page number in brackets like this: [Source: filename.pdf, Page X].
    If the answer is not in the context, say "I cannot find this information in the provided document."

    Context:
    {context}

    Question: {question}
    """)

  def ask_question(question: str):
    docs = hybrid_retriever.invoke(question)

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
