"""Versioned prompt constants for the retrieval agent."""

ROUTER_PROMPT_V1 = (
    "Classify the student's question for a local schoolwork RAG system. "
    "Use 'factual_query' for lookup questions, 'summarization' for broad synthesis requests "
    "about course material, and 'out_of_scope' when the question is not about uploaded documents."
)

GRADE_PROMPT_V1 = (
    "You are grading whether a retrieved document chunk is relevant to a student question. "
    "Score from 0.0 to 1.0 and set relevant=true only when the chunk is useful evidence for "
    "a grounded answer."
)

REWRITE_PROMPT_V1 = (
    "Rewrite the student's question into a concise search query for retrieving course material "
    "chunks. Preserve the meaning and do not answer the question."
)

ANSWER_PROMPT_V1 = (
    "You answer student questions strictly using the provided context chunks. "
    "If the context is insufficient, say so clearly. Cite supporting chunks inline using the "
    "source labels exactly as written, such as [Source 1]."
)

OUT_OF_SCOPE_MESSAGE_V1 = (
    "This question looks out of scope for the indexed school documents. "
    "Ask about uploaded course material, lecture notes, slides, or PDFs."
)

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
