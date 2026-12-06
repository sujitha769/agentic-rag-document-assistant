from datasets import Dataset
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from rag_engine import build_rag_chain
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, faithfulness

load_dotenv()

# 1. Mana sample.pdf meeda RAG pipeline load chesthunnam
ask_fn = build_rag_chain("sample.pdf")

# 2. Test questions & expected ground-truth answers
questions = [
    "What are the standard office hours?",
    "How many days of paid leave do full-time employees get?",
]
ground_truths = [
    "Standard office hours are 9:30 AM to 6:30 PM IST.",
    "Every full-time employee gets 24 days of paid leave per year.",
]

answers = []
contexts = []

print("Running RAG pipeline on test questions...")
for q in questions:
  ans, docs = ask_fn(q)
  answers.append(ans)
  contexts.append([d.page_content for d in docs])

# 3. Ragas dataset format loki marchadam
data = {
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths,
}
dataset = Dataset.from_dict(data)

# 4. Gemini & HuggingFace embeddings tho Ragas evaluation run cheydam
evaluator_llm = LangchainLLMWrapper(
    ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
)
evaluator_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Evaluating with Ragas (Faithfulness & Answer Relevancy)...")
results = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy],
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
)

print("\n--- RAGAS EVALUATION SCORES ---")
print(results)
