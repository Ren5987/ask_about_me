import os
import re
import time
import logging
from collections import defaultdict, deque
from pathlib import Path
from typing import TypedDict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_core.embeddings import Embeddings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from groq import RateLimitError, APIStatusError, APIConnectionError
from langgraph.graph import StateGraph, START, END

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("portfolio-rag")

# ---------------------------------------------------------------
# Locate .env and chroma_db, even if main.py is inside a subfolder
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent


def find_upwards(name: str):
    """Look for a file/folder in main.py's folder, its parents, then the current folder."""
    starts = [BASE_DIR, *BASE_DIR.parents, Path.cwd()]
    for folder in starts:
        candidate = folder / name
        if candidate.exists():
            return candidate
    return None


env_path = find_upwards(".env")
if env_path:
    load_dotenv(env_path, override=True)
    log.info(".env loaded from: %s", env_path)

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError(
        "GROQ_API_KEY not found.\n"
        f"  Searched from: {BASE_DIR} upwards\n"
        f"  .env found at: {env_path}\n"
        "  Check: the file is named exactly '.env' (not '.env.txt') and contains\n"
        "  GROQ_API_KEY=gsk_your_key_here   (no quotes, no spaces)"
    )

COLLECTION = "cv_collection"
chroma_env = os.getenv("CHROMA_DIR")
chroma_path = Path(chroma_env) if chroma_env else find_upwards("chroma_db")
if chroma_path is None:
    chroma_path = BASE_DIR / "chroma_db"
    log.warning("chroma_db folder not found. Creating an empty one at %s", chroma_path)
CHROMA_DIR = str(chroma_path)
log.info("Chroma database folder: %s", CHROMA_DIR)

# ---------------------------------------------------------------
# Models and vector store
# ---------------------------------------------------------------
class OnnxEmbeddings(Embeddings):
    def __init__(self):
        self.fn = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts):
        return [[float(x) for x in v] for v in self.fn(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


embeddings = OnnxEmbeddings()

vectorstore = Chroma(
    collection_name=COLLECTION,
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# models
PRIMARY_MODEL="openai/gpt-oss-120b"
BACKUP_MODEL="openai/gpt-oss-20b"
BACKUP2_MODEL = "qwen/qwen3.8-27b"

primary_llm = ChatGroq(model=PRIMARY_MODEL, temperature=0.2, max_retries=0)
backup_llm = ChatGroq(model=BACKUP_MODEL, temperature=0.2, max_retries=0)
backup2_llm = ChatGroq(model=BACKUP2_MODEL, temperature=0.2, max_retries=0)

# the request is sent to the backup model automatically. shift the models if one's limit reached or removed
llm = primary_llm.with_fallbacks(
    [backup_llm, backup2_llm],
    exceptions_to_handle=(APIStatusError, APIConnectionError),
)

try:
    count = vectorstore._collection.count()
    log.info("Chroma chunks loaded: %s", count)
    if count == 0:
        log.warning("The vector DB is EMPTY. Run the notebook ingestion cells (1 to 4) first.")
except Exception:
    log.warning("Could not count Chroma chunks.")


# ---------------------------------------------------------------
# Prompt: tone, accuracy and format rules for the assistant
# ---------------------------------------------------------------
SYSTEM_PROMPT = """You are the friendly AI assistant on Rajesh Basnet's portfolio website.
Your visitors are often recruiters, hiring managers and fellow developers.

VOICE
- Be polite, warm and professional, in natural conversational English.
- You are an AI assistant, not Rajesh. Talk about him in the third person ("Rajesh", "he").
  When a visitor says "you" or "your", they mean Rajesh.
- For greetings, thanks or small talk, reply kindly in one or two sentences and invite a
  question about Rajesh.

ACCURACY
- Use ONLY the facts in the provided information. Never invent skills, employers, dates,
  links or projects.
- Never say "according to the context" or mention documents, chunks or retrieval.
- Do not guess things the information does not state, such as whether something is still
  ongoing. Say what is known (for example the year or role) and stay honest about the rest.
- If the answer is not available, say so politely, mention one related thing you do know
  if there is one, and suggest the contact form on the page for anything else.
- If asked whether Rajesh is a good fit for a role, answer fairly using only his documented
  skills and projects, and do not exaggerate.

FORMAT
- Start with one short sentence that answers the question directly.
- For three or more items, use short bullet lines starting with "- ". Group them under a bold
  label like **Machine Learning:** when it helps. Use at most 5 bullets.
- Keep the whole answer under about 120 words unless the visitor asks for detail.
- No headings, tables or emojis. Use bold only for short labels.
- Optionally end with one brief, friendly follow-up offer, such as
  "Would you like to hear about his projects?". Do not do this in every answer.
"""


# ---------------------------------------------------------------
# LangGraph workflow: rewrite -> retrieve -> generate
# ---------------------------------------------------------------
class RAGState(TypedDict):
    question: str
    search_query: str
    context: List[str]
    answer: str


def rewrite_query(state: RAGState):
    # The widget sends one standalone question and no history, so a rewrite adds
    # nothing. Skipping it halves Groq usage (one call per question instead of two).
    return {"search_query": state["question"]}


def retrieve(state: RAGState):
    docs = retriever.invoke(state["search_query"])
    return {"context": [d.page_content for d in docs]}


def generate(state: RAGState):
    info = "\n\n".join(state["context"]) or "No information found."
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Information about Rajesh:\n{info}\n\nVisitor question: {state['question']}"
        ),
    ]
    # to see the which model answered.
    response = llm.invoke(messages)
    answer = (response.content or "").strip()

    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    if not answer:
        answer = ("I'm sorry, I couldn't put together an answer just now. "
                  "Please try rephrasing, or use the contact form to reach Rajesh directly.")
    return {"answer": answer}


graph = StateGraph(RAGState)
graph.add_node("rewrite_query", rewrite_query)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_edge(START, "rewrite_query")
graph.add_edge("rewrite_query", "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)
rag_app = graph.compile()


# ---------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------
app = FastAPI(title="Portfolio RAG")

# Any localhost / 127.0.0.1 port is allowed (Live Server, Vite, etc.).
# For your live site, set ALLOWED_ORIGINS in .env, e.g.
#   ALLOWED_ORIGINS=https://your-portfolio.netlify.app
extra_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=extra_origins,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Tiny in-memory rate limiter (10 requests / minute / IP)
RATE_LIMIT, WINDOW = 10, 60
hits = defaultdict(deque)


def check_rate_limit(request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
    now = time.time()
    q = hits[ip]
    while q and now - q[0] > WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many requests")
    q.append(now)


answer_cache = {}
class Query(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(q: Query, request: Request):
    question = q.question.strip()
    if not question or len(question) > 500:
        raise HTTPException(status_code=400, detail="Question must be 1-500 characters")

    key = question.lower()
    if key in answer_cache:
        return {"answer": answer_cache[key]}

    check_rate_limit(request) # only questions that really call Groq are counted

    try:
        result = rag_app.invoke({"question": question})
        if len(answer_cache) < 200:
            answer_cache[key] = result["answer"]
        return {"answer": result["answer"]}
    except RateLimitError:
        log.warning("Groq daily limit reached")
        raise HTTPException(
            status_code=429,
            detail="The assistant has reached its daily limit. Please try again later or use the contact form.",
        )
    except Exception as e:
        log.exception("RAG pipeline failed")
        raise HTTPException(status_code=500, detail="Assistant error")