from src.documents.ingest import _document_id


def test_document_id_is_deterministic():
    a = _document_id("report", "/path/to/file.pdf")
    b = _document_id("report", "/path/to/file.pdf")
    assert a == b


def test_document_id_differs_by_source_type_and_identity():
    a = _document_id("report", "/path/to/file.pdf")
    b = _document_id("pdf", "/path/to/file.pdf")
    c = _document_id("report", "/other/path.pdf")
    assert len({a, b, c}) == 3


def test_document_id_is_prefixed_by_source_type():
    assert _document_id("project_website", "x").startswith("project_website_")
