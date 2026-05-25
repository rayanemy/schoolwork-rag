"""LangGraph retrieval workflow."""

from __future__ import annotations

from typing import cast

from langgraph.graph import END, START, StateGraph

from schoolwork_rag.agent.nodes import AgentOutcome, AgentState, RetrievalNodes
from schoolwork_rag.config import Settings
from schoolwork_rag.llm.ollama_client import LLMClient
from schoolwork_rag.retrieval.vector_store import VectorStore


class RetrievalAgent:
    """LangGraph wrapper for agentic retrieval."""

    def __init__(
        self, settings: Settings, vector_store: VectorStore, llm_client: LLMClient
    ) -> None:
        self._settings = settings
        self._nodes = RetrievalNodes(
            settings=settings,
            vector_store=vector_store,
            llm_client=llm_client,
        )
        builder = StateGraph(AgentState)
        builder.add_node("route_question", self._nodes.router)
        builder.add_node("retrieve_chunks", self._nodes.retrieve)
        builder.add_node("grade_chunks", self._nodes.grade)
        builder.add_node("compose_answer", self._nodes.answer)
        builder.add_edge(START, "route_question")
        builder.add_conditional_edges(
            "route_question",
            self._nodes.route_after_router,
            {"retrieve": "retrieve_chunks", "answer": "compose_answer"},
        )
        builder.add_edge("retrieve_chunks", "grade_chunks")
        builder.add_conditional_edges(
            "grade_chunks",
            self._nodes.route_after_grade,
            {"retrieve": "retrieve_chunks", "answer": "compose_answer"},
        )
        builder.add_edge("compose_answer", END)
        self._graph = builder.compile()

    def run(self, question: str, k: int) -> AgentOutcome:
        """Execute the retrieval graph for one question."""
        final_state = cast(
            AgentState,
            self._graph.invoke(
                {
                    "question": question,
                    "rewritten_question": "",
                    "candidates": [],
                    "graded_chunks": [],
                    "answer": "",
                    "retry_count": 0,
                    "steps_log": [],
                    "k": min(max(k, 1), self._settings.max_top_k),
                    "route": "retrieve",
                    "needs_retry": False,
                    "tokens_used": 0,
                }
            ),
        )
        return self._nodes.to_outcome(final_state)
