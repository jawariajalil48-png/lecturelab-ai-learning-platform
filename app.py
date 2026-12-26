"""LectureLab - AI-Powered Lecture Generation and Personalized Learning.

Run locally from the project root (desktop IDE terminal):
    streamlit run app.py

Six sections: Dashboard, Lecture Generator, AI Prediction,
Learning Agent, Knowledge Graph, Learning DNA.
"""

import streamlit as st

from pages import (
    ai_prediction,
    dashboard,
    knowledge_graph,
    learning_agent,
    learning_dna,
    lecture_generator,
)
from agent.journey import clear_journey_results, load_journey_results
from pages.ui import SECTION_META, apply_theme, footer

SECTIONS = {
    "Dashboard": dashboard.render,
    "Lecture Generator": lecture_generator.render,
    "AI Prediction": ai_prediction.render,
    "Learning Agent": learning_agent.render,
    "Knowledge Graph": knowledge_graph.render,
    "Learning DNA": learning_dna.render,
}


def _section_label(name: str) -> str:
    icon, _kind, badge = SECTION_META[name]
    return f"{icon}  {name}  ·  {badge}"


def main() -> None:
    st.set_page_config(page_title="LectureLab", page_icon="🎓", layout="wide",
                       initial_sidebar_state="expanded")
    apply_theme()
    if "journey_results" not in st.session_state:
        st.session_state["journey_results"] = load_journey_results()

    with st.sidebar:
        st.markdown("## 🎓 LectureLab")
        st.caption("From learning material to a complete learning experience.")
        st.markdown("**CSC262 · AI Lab Terminal**")
        mode = st.radio("Mode", ["Student", "Teacher"], key="mode",
                        horizontal=True,
                        help="Student: explanations and revision. "
                             "Teacher: objectives, flow and speaker notes.")
        st.divider()
        section = st.radio("Section", list(SECTIONS.keys()), key="section",
                           format_func=_section_label)
        st.divider()
        journey = st.session_state.get("journey_results") or {}
        quiz = st.session_state.get("quiz_result") or {}
        agent_state = {}
        if "agent_session" in st.session_state:
            agent_state = st.session_state["agent_session"].state.snapshot()
        if journey or quiz or agent_state:
            st.markdown("**Your learning journey**")
            if quiz:
                st.caption(f"Quiz: {quiz.get('score')}/{quiz.get('total')} "
                           f"({quiz.get('percentage', 0):.0f}%)")
            if journey:
                st.caption(f"Profile concepts: {len(journey)}")
            if agent_state:
                st.caption(f"Agent: {agent_state['attempts']} attempts · "
                           f"score {agent_state['score']} · "
                           f"progress {agent_state['progress']:.0%}")
            st.caption("Saved locally on this machine "
                       "(data/journey_profile.json).")
            if st.button("Reset journey"):
                clear_journey_results()
                st.session_state["journey_results"] = {}
                st.session_state.pop("quiz_result", None)
                st.rerun()
        else:
            st.caption("Tip: generate a lecture and submit its quiz to start "
                       "your connected learning journey.")
        st.divider()
        st.caption("COMSATS University Islamabad\nDepartment of Software Engineering")

    SECTIONS[section](mode)
    footer()


if __name__ == "__main__":
    main()
