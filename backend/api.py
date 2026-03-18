from __future__ import annotations

from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from qa_engine import CampusQASystem


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=8, ge=3, le=12)


class ApplyCorpusRequest(BaseModel):
    corpus: str = Field(min_length=20)


app = FastAPI(title="Campus QA API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

qa_system = CampusQASystem()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/demo-queries")
def demo_queries() -> dict[str, List[str]]:
    return {"queries": qa_system.demo_queries()}


@app.get("/context")
def get_context() -> dict[str, str]:
    return {"context": qa_system.context}


@app.post("/context")
def set_context(payload: ApplyCorpusRequest) -> dict[str, str]:
    qa_system.context = payload.corpus
    return {"message": "Custom corpus applied."}


@app.post("/ask")
def ask(payload: AskRequest) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    explanation = qa_system.explain(question=question, top_k=payload.top_k)

    return {
        "question": question,
        "answer": explanation.result.answer,
        "score": explanation.result.score,
        "start": explanation.result.start,
        "end": explanation.result.end,
        "input_token_count": explanation.input_token_count,
        "context_window_used": explanation.context_window_used,
        "highlighted_context": explanation.highlighted_context,
        "top_start_tokens": [
            {
                "token": token.token,
                "char_start": token.char_start,
                "char_end": token.char_end,
                "probability": token.probability,
            }
            for token in explanation.top_start_tokens
        ],
        "top_end_tokens": [
            {
                "token": token.token,
                "char_start": token.char_start,
                "char_end": token.char_end,
                "probability": token.probability,
            }
            for token in explanation.top_end_tokens
        ],
    }
