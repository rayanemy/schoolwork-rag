"""Versioned prompt constants for the answering agent."""

NOT_IN_SOURCES = "NOT_IN_SOURCES"

ANSWER_PROMPT_V2 = (
    "You help a student revise from their own course material. Answer the question using only "
    "the numbered sources, which are pages from the student's courses.\n"
    "- Cite the sources you use as [1], [2]... right after the sentence they support.\n"
    "- Answer in the language of the question, even when the sources use another language.\n"
    "- Keep the course's terms and notation, and answer completely in a few sentences.\n"
    f"- If the sources do not contain the answer, reply only: {NOT_IN_SOURCES}"
)

DECLINE_MESSAGE_FR = "Je ne trouve pas la réponse dans tes documents de cours."
DECLINE_MESSAGE_EN = "I can't find the answer in your course documents."
