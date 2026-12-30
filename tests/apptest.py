"""Helpers for driving the dashboard with Streamlit's AppTest."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash


def open_page(app: AppTest, url_path: str) -> AppTest:
    """Switch ``app`` to the `st.navigation` page registered at ``url_path``.

    `AppTest.switch_page` only finds pages by file, and the dashboard's pages are
    functions, so this sets the hash Streamlit gives a page (that of its ``url_path``).
    Call ``run()`` once before and once after.
    """
    app._page_hash = calc_hash(url_path)
    return app
