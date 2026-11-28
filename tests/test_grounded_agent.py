from collections.abc import Iterator

import numpy as np

from schoolwork_rag.agent import prompts
from schoolwork_rag.agent.grounded import (
    GroundedAgent,
    GroundedAnswer,
    SourcesFound,
    Token,
    check_citations,
    looks_french,
)
from schoolwork_rag.retrieval.hybrid import Chunk, HybridIndex

PAGES = [
    ("AO", "Le registre PC contient l'adresse de la prochaine instruction."),
    ("SGBD", "A transaction is atomic: it is applied entirely or not at all."),
]


class FakeChat:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.reasoning: list[bool] = []

    def stream(self, system: str, user: str, reasoning: bool = False) -> Iterator[str]:
        self.prompts.append(user)
        self.reasoning.append(reasoning)
        # in two pieces, as a model would stream it
        yield self.reply[:5]
        yield self.reply[5:]


def index() -> HybridIndex:
    chunks = [
        Chunk(
            id=f"{course}#{n}",
            doc=f"IE {course}/course.pdf",
            page=n,
            text=text,
            metadata={"course": course, "doc_type": "lecture"},
        )
        for n, (course, text) in enumerate(PAGES, 1)
    ]
    return HybridIndex.from_vectors(chunks, np.eye(2, dtype=np.float32), lambda query: [1.0, 1.0])


def test_citations_of_sources_never_shown_are_removed() -> None:
    answer, cited = check_citations("PC holds the next address [2]. It is a register [7][2].", 3)

    assert answer == "PC holds the next address [2]. It is a register [2]."
    assert cited == [2]


def test_question_language_is_detected() -> None:
    assert looks_french("Quel est le rôle du registre PC ?")
    assert not looks_french("What does the PC register hold?")


def test_answer_keeps_valid_citations() -> None:
    chat = FakeChat("Le PC contient l'adresse de la prochaine instruction [1].")

    result = GroundedAgent(index(), chat, k=2).run("Que contient le registre PC ?")

    assert not result.declined and result.cited == [1]
    assert "[1] AO · lecture" in chat.prompts[0]


def test_model_saying_not_in_sources_becomes_a_decline() -> None:
    chat = FakeChat(prompts.NOT_IN_SOURCES)

    result = GroundedAgent(index(), chat).run("Qu'est-ce que MapReduce ?")

    assert result.declined and result.answer == prompts.DECLINE_MESSAGE_FR and result.cited == []


def test_low_scores_decline_without_calling_the_model() -> None:
    chat = FakeChat("unused")

    result = GroundedAgent(index(), chat, min_score=10.0).run("What is MapReduce?")

    assert result.declined and result.answer == prompts.DECLINE_MESSAGE_EN and chat.prompts == []


def test_course_filter_keeps_only_that_course() -> None:
    chat = FakeChat("Atomic [1].")

    result = GroundedAgent(index(), chat).run("Is a transaction atomic?", course="SGBD")

    assert [chunk.metadata["course"] for chunk, _ in result.sources] == ["SGBD"]


def test_stream_sends_sources_then_tokens_then_the_checked_answer() -> None:
    chat = FakeChat("Le PC contient l'adresse [1][9].")

    events = list(GroundedAgent(index(), chat, k=2).stream("Que contient le registre PC ?"))

    assert [type(event) for event in events] == [SourcesFound, Token, Token, GroundedAnswer]
    done = events[-1]
    assert isinstance(done, GroundedAnswer)
    assert done.answer == "Le PC contient l'adresse [1]." and done.cited == [1]
    assert set(done.timings) == {"retrieve", "first_token", "answer"}


def test_reasoning_reaches_the_model_only_when_asked() -> None:
    chat = FakeChat("Le PC contient l'adresse de la prochaine instruction [1].")
    agent = GroundedAgent(index(), chat, k=2)

    agent.run("Que contient le registre PC ?")
    agent.run("Que contient le registre PC ?", reasoning=True)
    list(agent.stream("Que contient le registre PC ?", reasoning=True))

    assert chat.reasoning == [False, True, True]
