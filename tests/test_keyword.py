from schoolwork_rag.retrieval.keyword import KeywordIndex, tokenize


def test_tokenize_ignores_case_and_accents() -> None:
    assert tokenize("Transformée de FOURIER, à l'écoute") == [
        "transformee",
        "de",
        "fourier",
        "a",
        "l",
        "ecoute",
    ]


def test_rare_matching_terms_rank_first() -> None:
    texts = [
        "the processor executes instructions",
        "the msp430 processor has sixteen registers",
        "instructions are stored in memory",
    ]
    results = KeywordIndex(texts).search("msp430 registers", k=3)

    assert results[0][0] == 1
    assert all(index != 0 for index, _ in results)


def test_skipped_texts_are_never_returned() -> None:
    index = KeywordIndex(["sql update syntax", "sql update example"])

    assert [i for i, _ in index.search("sql update", k=2, skip=[0])] == [1]
