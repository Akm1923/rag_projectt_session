"""LLM and LCEL retrieval-chain construction.

Uses LangChain Expression Language (LCEL) exclusively — no legacy
RetrievalQA chains. Built with `create_retrieval_chain` and
`create_stuff_documents_chain`, both of which are documented as the
modern replacements for the deprecated RetrievalQA class.
"""

from __future__ import annotations

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from src.config import GROQ_API_KEY, get_active_model

# --- System prompt -----------------------------------------------------------
# Hard-coded grounding rules. The LLM is told to reply with the exact phrase
# "Not found in document" whenever the context does not contain the answer,
# which is what the rest of the app surfaces to the user.
SYSTEM_PROMPT = """You are a strict document-grounded assistant. You must answer \
questions using ONLY the information in the context below.

Strict rules:
1. If the answer is not present in the context, reply with EXACTLY this \
string and nothing else: Not found in document
2. Never use external knowledge, prior training, or assumptions.
3. Never infer, paraphrase, or hallucinate details that are not in the \
context.
4. When the answer IS in the context, quote or closely paraphrase it and \
keep the response concise.

Context:
{context}"""


def get_llm(model_name: str | None = None, temperature: float = 0) -> ChatGroq:
    """Instantiate the Groq-hosted chat model.

    Note: if the primary model (`openai/gpt-oss-safeguard-20b`) is not
    available on your Groq tier, set GROQ_USE_FALLBACK=true in `.env` to
    switch the app over to `llama3-8b-8192`.
    """
    return ChatGroq(
        model=model_name or get_active_model(),
        temperature=temperature,
        groq_api_key=GROQ_API_KEY,
    )


def create_rag_chain(vector_store: FAISS) -> Runnable:
    """Wire up the LCEL retrieval chain over `vector_store`."""
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )

    # Stuff retrieved documents into the prompt as {context}.
    question_answer_chain = create_stuff_documents_chain(llm, prompt)

    # Glue a retriever (default: similarity search) to the QA chain.
    retrieval_chain = create_retrieval_chain(
        retriever=vector_store.as_retriever(),
        combine_docs_chain=question_answer_chain,
    )
    return retrieval_chain


def generate_response(chain: Runnable, question: str) -> str:
    """Invoke the RAG chain and return the assistant's answer text.

    Falls back to the safety phrase if the chain returns no `answer` key.
    """
    result = chain.invoke({"input": question})
    return result.get("answer") or "Not found in document"
