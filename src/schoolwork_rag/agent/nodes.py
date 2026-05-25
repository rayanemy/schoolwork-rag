"""LangGraph node implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from langchain_core.documents import Document

from schoolwork_rag.agent import prompts
from schoolwork_rag.config import Settings
from schoolwork_rag.llm.ollama_client import AnswerResult, LLMClient, RouteDecision
from schoolwork_rag.retrieval.vector_store import VectorStore


class AgentState(TypedDict):
    """State carried across the retrieval graph."""

    question: str
    rewritten_question: str
    candidates: list[Document]
    graded_chunks: list[Document]
    answer: str
    retry_count: int
    steps_log: list[dict[str, object]]
    k: int
    route: str
    needs_retry: bool
    tokens_used: int


@dataclass(slots=True)
class AgentOutcome:
    """Final output of the retrieval agent."""

    answer: str
    sources: list[Document]
    retrieval_steps: list[dict[str, object]]


class RetrievalNodes:
    """Node set bound to the configured vector store and LLM client."""

    def __init__(
        self, settings: Settings, vector_store: VectorStore, llm_client: LLMClient
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._llm_client = llm_client

    def router(self, state: AgentState) -> AgentState:
        """Classify the question and optionally short-circuit."""
        decision: RouteDecision = self._llm_client.route_question(state["question"])
        steps = list(state["steps_log"])
        steps.append(
            {
                "step": "router",
                "decision": decision.decision,
                "reason": decision.reason,
                "prompt_version": "ROUTER_PROMPT_V1",
            }
        )
        route = "answer" if decision.decision == "out_of_scope" else "retrieve"
        answer = prompts.OUT_OF_SCOPE_MESSAGE_V1 if route == "answer" else state["answer"]
        return {
            **state,
            "steps_log": steps,
            "route": route,
            "answer": answer,
        }

    def retrieve(self, state: AgentState) -> AgentState:
        """Retrieve candidate chunks from the vector store."""
        query = state["rewritten_question"] or state["question"]
        candidates = self._vector_store.similarity_search(query=query, k=state["k"])
        steps = list(state["steps_log"])
        steps.append(
            {
                "step": "retrieve",
                "query": query,
                "candidates_found": len(candidates),
            }
        )
        return {
            **state,
            "candidates": candidates,
            "graded_chunks": [],
            "steps_log": steps,
        }

    def grade(self, state: AgentState) -> AgentState:
        """Filter candidates down to relevant chunks and decide on retry."""
        graded_chunks: list[Document] = []
        for candidate in state["candidates"]:
            grade = self._llm_client.grade_chunk(state["question"], candidate)
            if grade.relevant and grade.score >= self._settings.grading_threshold:
                metadata = dict(candidate.metadata)
                metadata["relevance_score"] = round(grade.score, 4)
                metadata["grade_reason"] = grade.reason
                graded_chunks.append(
                    Document(page_content=candidate.page_content, metadata=metadata)
                )

        needs_retry = (
            len(graded_chunks) < self._settings.retry_min_relevant
            and state["retry_count"] < self._settings.max_retries
        )
        rewritten_question = state["rewritten_question"]
        retry_count = state["retry_count"]
        if needs_retry:
            rewritten_question = self._llm_client.rewrite_query(state["question"])
            retry_count += 1

        steps = list(state["steps_log"])
        steps.append(
            {
                "step": "grade",
                "relevant": len(graded_chunks),
                "rejected": max(len(state["candidates"]) - len(graded_chunks), 0),
                "threshold": self._settings.grading_threshold,
                "prompt_version": "GRADE_PROMPT_V1",
                "retry_scheduled": needs_retry,
            }
        )
        return {
            **state,
            "graded_chunks": graded_chunks,
            "rewritten_question": rewritten_question,
            "retry_count": retry_count,
            "needs_retry": needs_retry,
            "steps_log": steps,
        }

    def answer(self, state: AgentState) -> AgentState:
        """Synthesize a final grounded answer."""
        if state["answer"]:
            steps = list(state["steps_log"])
            steps.append(
                {"step": "answer", "tokens_used": 0, "prompt_version": "OUT_OF_SCOPE_MESSAGE_V1"}
            )
            return {
                **state,
                "steps_log": steps,
                "tokens_used": 0,
            }

        answer_result: AnswerResult = self._llm_client.answer_question(
            question=state["question"],
            contexts=state["graded_chunks"],
        )
        steps = list(state["steps_log"])
        steps.append(
            {
                "step": "answer",
                "tokens_used": answer_result.tokens_used,
                "prompt_version": "ANSWER_PROMPT_V1",
            }
        )
        return {
            **state,
            "answer": answer_result.answer,
            "tokens_used": answer_result.tokens_used,
            "steps_log": steps,
        }

    @staticmethod
    def route_after_router(state: AgentState) -> str:
        """Branch after routing."""
        return state["route"]

    @staticmethod
    def route_after_grade(state: AgentState) -> str:
        """Branch after grading."""
        return "retrieve" if state["needs_retry"] else "answer"

    @staticmethod
    def to_outcome(state: AgentState) -> AgentOutcome:
        """Convert terminal state to an API-friendly outcome."""
        return AgentOutcome(
            answer=state["answer"],
            sources=state["graded_chunks"],
            retrieval_steps=state["steps_log"],
        )
