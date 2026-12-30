"""Streamlit entry point of the RAGJury dashboard.

Run it with ``ragjury dashboard``, or ``streamlit run streamlit_app.py`` from the
repository root. More pages join the navigation as the phases add them.
"""

import streamlit as st

from ragjury.dashboard.views import (
    compare,
    drilldown,
    home,
    judge,
    label,
    pareto,
    regressions,
    review,
    slices,
)


def main() -> None:
    """Configure the app and run the selected page."""
    st.set_page_config(page_title="RAGJury", page_icon=":material/gavel:", layout="wide")
    pages = [
        st.Page(home.render, title="Home", url_path="home", icon=":material/home:", default=True),
        st.Page(
            compare.render, title="Compare", url_path="compare", icon=":material/compare_arrows:"
        ),
        st.Page(
            regressions.render,
            title="Regressions",
            url_path="regressions",
            icon=":material/trending_down:",
        ),
        st.Page(slices.render, title="Slices", url_path="slices", icon=":material/grid_view:"),
        st.Page(
            drilldown.render, title="Drill-down", url_path="drilldown", icon=":material/zoom_in:"
        ),
        st.Page(pareto.render, title="Pareto", url_path="pareto", icon=":material/scatter_plot:"),
        st.Page(review.render, title="Review", url_path="review", icon=":material/fact_check:"),
        st.Page(label.render, title="Label", url_path="label", icon=":material/rule:"),
        st.Page(judge.render, title="Judge", url_path="judge", icon=":material/balance:"),
    ]
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
