from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import pipeline


@dataclass
class QAResult:
    answer: str
    score: float
    start: int
    end: int


@dataclass
class TokenScore:
    token: str
    char_start: int
    char_end: int
    probability: float


@dataclass
class QAExplanation:
    result: QAResult
    highlighted_context: str
    top_start_tokens: List[TokenScore]
    top_end_tokens: List[TokenScore]
    input_token_count: int
    context_window_used: bool


class CampusQASystem:
    """Simple extractive QA system using a pretrained BERT-style model."""

    def __init__(
        self,
        corpus_path: str = "data/campus_policies.txt",
        model_name: str = "deepset/roberta-base-squad2",
    ) -> None:
        self.corpus_path = Path(corpus_path)
        self.model_name = model_name
        self.context = self._load_context()
        self.qa_pipeline = pipeline("question-answering", model=self.model_name)
        self.tokenizer = self.qa_pipeline.tokenizer
        self.model = self.qa_pipeline.model

    def _load_context(self) -> str:
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")
        return self.corpus_path.read_text(encoding="utf-8")

    def ask(self, question: str) -> QAResult:
        return self.explain(question).result

    def _highlight_answer(self, answer_start: int, answer_end: int) -> str:
        left = self.context[:answer_start]
        answer = self.context[answer_start:answer_end]
        right = self.context[answer_end:]
        return f"{left}<mark>{answer}</mark>{right}"

    def _token_scores(
        self,
        question: str,
        top_k: int,
    ) -> Tuple[List[TokenScore], List[TokenScore], int, bool]:
        encoded = self.tokenizer(
            question,
            self.context,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation="only_second",
            max_length=512,
        )

        offsets = encoded.pop("offset_mapping")[0].tolist()
        sequence_ids = encoded.sequence_ids(0)

        with torch.no_grad():
            outputs = self.model(**encoded)

        start_probs = torch.softmax(outputs.start_logits[0], dim=-1).tolist()
        end_probs = torch.softmax(outputs.end_logits[0], dim=-1).tolist()
        input_token_count = int(encoded["input_ids"].shape[1])
        context_window_used = len(self.tokenizer(self.context)["input_ids"]) > 512

        context_indices = [
            idx
            for idx, sid in enumerate(sequence_ids)
            if sid == 1 and offsets[idx][1] > offsets[idx][0]
        ]

        start_ranked = sorted(
            context_indices,
            key=lambda idx: start_probs[idx],
            reverse=True,
        )[:top_k]
        end_ranked = sorted(
            context_indices,
            key=lambda idx: end_probs[idx],
            reverse=True,
        )[:top_k]

        top_start_tokens = [
            TokenScore(
                token=self.context[offsets[idx][0] : offsets[idx][1]],
                char_start=int(offsets[idx][0]),
                char_end=int(offsets[idx][1]),
                probability=float(start_probs[idx]),
            )
            for idx in start_ranked
        ]

        top_end_tokens = [
            TokenScore(
                token=self.context[offsets[idx][0] : offsets[idx][1]],
                char_start=int(offsets[idx][0]),
                char_end=int(offsets[idx][1]),
                probability=float(end_probs[idx]),
            )
            for idx in end_ranked
        ]

        return top_start_tokens, top_end_tokens, input_token_count, context_window_used

    def explain(self, question: str, top_k: int = 8) -> QAExplanation:
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        output: Dict[str, object] = self.qa_pipeline(
            question=question,
            context=self.context,
        )

        result = QAResult(
            answer=str(output["answer"]),
            score=float(output["score"]),
            start=int(output["start"]),
            end=int(output["end"]),
        )

        top_start_tokens, top_end_tokens, input_token_count, context_window_used = (
            self._token_scores(question=question, top_k=top_k)
        )

        return QAExplanation(
            result=result,
            highlighted_context=self._highlight_answer(result.start, result.end),
            top_start_tokens=top_start_tokens,
            top_end_tokens=top_end_tokens,
            input_token_count=input_token_count,
            context_window_used=context_window_used,
        )

    def demo_queries(self) -> List[str]:
        return [
            "What is the minimum attendance required for exams?",
            "How many books can a student borrow from the library?",
            "What is the hostel in-time on weekends?",
            "What is the fine for late library returns?",
            "What CGPA is needed for a merit scholarship?",
        ]
