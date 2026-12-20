"""Run the real Streamlit page without a browser (keyword retriever, so no model download)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens here
    at = AppTest.from_file(APP, default_timeout=120)
    return at


def test_unavailable_llms_are_hidden_and_question_is_answered(app):
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox[1].options == ["auto", "extractive"]
    app.sidebar.selectbox[0].select("tfidf").run()
    app.text_input[0].input("What is temperature scaling?").run()
    assert not app.exception
    assert any("calibration.md" in e.label for e in app.expander)


def _upload(app, name, data, mime="text/plain"):
    app.run()
    app.sidebar.selectbox[0].select("tfidf").run()
    app.sidebar.file_uploader[0].upload(name, data, mime).run()


def test_uploaded_file_is_used_and_kept_in_the_session(app):
    _upload(app, "cats.txt", b"Cats sleep for most of the day because hunting takes a lot of energy.")
    assert not app.exception and not app.error
    first = app.session_state["upload_pipe"]
    app.text_input[0].input("Why do cats sleep?").run()
    assert any("cats.txt" in e.label for e in app.expander)
    assert app.session_state["upload_pipe"] is first  # not indexed again


def test_unreadable_uploads_show_an_error_not_a_crash(app):
    _upload(app, "empty.txt", b"  ")
    assert not app.exception and "No text found" in app.error[0].value


def test_broken_pdf_shows_an_error(app):
    _upload(app, "bad.pdf", b"not a pdf", "application/pdf")
    assert not app.exception and len(app.error) == 1
