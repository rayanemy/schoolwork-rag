from __future__ import annotations

from schoolwork_rag.agent.graph import RetrievalAgent
from schoolwork_rag.retrieval.factory import create_vector_store
from tests.conftest import build_settings, make_chunk


def test_agent_graph_runs_full_retrieval_flow(workspace_tmp_path, fake_llm_client):
    settings = build_settings(workspace_tmp_path, backend="faiss")
    store = create_vector_store(settings, fake_llm_client)
    store.add_documents(
        [
            make_chunk(
                document_name="lecture_markov.txt",
                chunk_index=0,
                text="A Markov chain moves between states with transition probabilities.",
            )
        ]
    )
    agent = RetrievalAgent(settings=settings, vector_store=store, llm_client=fake_llm_client)

    outcome = agent.run("What is a Markov chain?", k=3)

    assert "Markov" in outcome.answer
    assert [step["step"] for step in outcome.retrieval_steps] == [
        "router",
        "retrieve",
        "grade",
        "answer",
    ]
    assert outcome.sources


def test_agent_graph_short_circuits_out_of_scope_questions(workspace_tmp_path, fake_llm_client):
    settings = build_settings(workspace_tmp_path, backend="faiss")
    store = create_vector_store(settings, fake_llm_client)
    agent = RetrievalAgent(settings=settings, vector_store=store, llm_client=fake_llm_client)

    outcome = agent.run("What's the weather in Paris?", k=3)

    assert "out of scope" in outcome.answer.lower()
    assert [step["step"] for step in outcome.retrieval_steps] == ["router", "answer"]
