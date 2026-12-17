from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_without_exception():
    script = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(script), default_timeout=30)
    app.run()
    assert not app.exception
    assert app.title
    assert "Enterprise RAG Workbench" in app.title[0].value
