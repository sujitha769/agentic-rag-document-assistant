import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="📄")
st.title("📄 Agentic RAG Document Assistant")
st.caption("Hybrid Search (ChromaDB + BM25) with Cloud & Local Private LLMs")

# Sidebar
with st.sidebar:
  st.header("1. Choose LLM Engine")
  model_choice = st.radio(
      "Select Inference Mode:",
      ["Local Private (Ollama Llama 3.2)", "Cloud API (Google Gemini)"],
  )
  provider = "ollama" if "Ollama" in model_choice else "gemini"

  st.header("2. Upload Document")
  uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

  if uploaded_file is not None:
    if st.button("Process PDF"):
      with st.spinner(f"Indexing '{uploaded_file.name}'..."):
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "application/pdf",
            )
        }
        data = {"provider": provider}
        res = requests.post(f"{API_URL}/upload", files=files, data=data)
        if res.status_code == 200:
          st.success(res.json()["message"])
          st.rerun()
        elif res.status_code == 409:
          st.warning(f"⚠️ {res.json()['detail']}")
        else:
          st.error(res.json().get("detail", "Upload failed"))

  st.divider()
  st.header("3. Uploaded Knowledge Base")
  try:
    files_res = requests.get(f"{API_URL}/files").json()
    stored_files = files_res.get("files", [])
    if not stored_files:
      st.caption("No documents uploaded yet.")
    else:
      for fname in stored_files:
        col1, col2 = st.columns([4, 1])
        col1.markdown(f"📄 `{fname}`")
        if col2.button("🗑️", key=f"del_{fname}", help=f"Delete {fname}"):
          with st.spinner(f"Deleting {fname}..."):
            del_res = requests.delete(
                f"{API_URL}/files/{fname}", params={"provider": provider}
            )
            if del_res.status_code == 200:
              st.toast(del_res.json()["message"])
              st.rerun()
  except Exception:
    st.error("Backend server offline.")

# Main Chat Interface
st.header("Ask Questions")

if "messages" not in st.session_state:
  st.session_state.messages = []

for msg in st.session_state.messages:
  with st.chat_message(msg["role"]):
    st.markdown(msg["content"])

if prompt := st.chat_input("Ask something from your uploaded PDFs..."):
  st.session_state.messages.append({"role": "user", "content": prompt})
  with st.chat_message("user"):
    st.markdown(prompt)

  with st.chat_message("assistant"):
    with st.spinner("Searching documents..."):
      res = requests.post(f"{API_URL}/ask", json={"question": prompt})
      if res.status_code == 200:
        data = res.json()
        answer = data["answer"]
        sources = data["sources"]

        st.markdown(answer)

        with st.expander("🔍 View Retrieved Source Chunks"):
          for s in sources:
            st.markdown(f"**{s['source']} — Page {s['page']}**")
            st.caption(s["snippet"])

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )
      else:
        err = res.json().get("detail", "Error getting answer")
        st.error(err)
