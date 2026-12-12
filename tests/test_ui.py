"""Headless test of the Streamlit UI's pause/resume flow."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_ui_handles_clarify_pause_and_renders_brief(world):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.text_input[0].set_value("Engineer, Texas")
    at.button[0].click().run()                       # form submit -> graph pauses
    assert not at.exception, at.exception
    assert len(at.text_input) >= 1 and "more detail" in at.info[0].value
    for ti in at.text_input:
        ti.set_value("software")
    at.button[0].click().run()                       # resume the same thread
    assert not at.exception, at.exception
    assert any("Talent Market Brief" in m.value for m in at.markdown)
