from __future__ import annotations

from schoolwork_rag.ingestion import loaders


def test_markdown_loader_falls_back_to_text_loader_on_missing_optional_dependency(
    workspace_tmp_path, monkeypatch
):
    markdown_file = workspace_tmp_path / "notes.md"
    markdown_file.write_text("# Title\nMarkov chains and graphs.", encoding="utf-8")

    class BrokenMarkdownLoader:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def load(self):
            raise ModuleNotFoundError("No module named 'markdown'")

    monkeypatch.setattr(loaders, "UnstructuredMarkdownLoader", BrokenMarkdownLoader)

    documents = loaders.load_documents(markdown_file)

    assert len(documents) == 1
    assert "Markov chains" in documents[0].page_content
