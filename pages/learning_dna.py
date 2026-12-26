"""Learning DNA: original personalised learning profile."""

import pandas as pd
import streamlit as st

from agent.journey import profile_from_results
from agent.learning_dna import before_after_demo, build_profile, recommend
from pages.ui import TEAL, go_to, section_header

CONCEPTS = ["Linear Regression", "Classification",
            "Graph Databases", "Intelligent Agents"]


def _show_profile(profile, show_chart: bool = False) -> None:
    st.markdown(f"**{profile.student_name}**")
    columns = st.columns(3)
    columns[0].metric("Progress", f"{profile.progress:.0%}")
    columns[1].metric("Attempts", profile.total_attempts)
    columns[2].metric("Recommended difficulty",
                      profile.recommended_difficulty.title())
    st.write(f"**Mastered:** {', '.join(profile.mastered_concepts) or 'none yet'}")
    st.write(f"**Developing:** {', '.join(profile.developing_concepts) or 'none'}")
    st.write(f"**Weak:** {', '.join(profile.weak_concepts) or 'none'}")
    if show_chart and profile.results:
        scores = pd.DataFrame(
            [{"Concept": concept, "Score": result.score}
             for concept, result in profile.results.items()])
        st.bar_chart(scores.set_index("Concept"), color=TEAL, height=260)
    st.dataframe(pd.DataFrame(recommend(profile)), hide_index=True,
                 width="stretch")


def render(mode: str) -> None:
    section_header(
        "🧬", "Learning DNA",
        "LectureLab's original extension. Learning DNA builds a personal "
        "profile from quiz performance, mastered and weak concepts, attempts "
        "and progress, then generates recommendations at the right difficulty.",
        "Original extension · Personalised profile")

    journey = st.session_state.get("journey_results") or {}
    st.markdown("### Your profile (connected flow)")
    if journey:
        st.success("Built from your Lecture Generator quiz and/or Adaptive "
                   "Agent answers. It is saved locally and updates as you learn.")
        _show_profile(profile_from_results(journey), show_chart=True)
        buttons = st.columns(2)
        buttons[0].button("Continue with adaptive agent", on_click=go_to,
                          args=("Learning Agent",), width="stretch")
        buttons[1].button("See graph recommendation", on_click=go_to,
                          args=("Knowledge Graph",), width="stretch")
    else:
        st.info("No saved profile yet. Generate a lecture and submit its "
                "quiz, or play the Adaptive Agent — your real profile will "
                "appear here. The demo profiles below are illustrative.")
        st.button("Generate a lecture + quiz", type="primary", on_click=go_to,
                  args=("Lecture Generator",))

    st.divider()
    st.markdown("### Try it: two students, different recommendations")
    st.caption("Move the sliders — the recommendations genuinely change "
               "with the learning data.")
    columns = st.columns(2)
    profiles = []
    defaults = {
        "Student A": [0.30, 0.40, 0.65, 0.45],
        "Student B": [0.92, 0.88, 0.85, 0.90],
    }
    for column, (name, scores) in zip(columns, defaults.items()):
        with column:
            st.markdown(f"#### {name}")
            results = {}
            for concept, default in zip(CONCEPTS, scores):
                score = st.slider(f"{name} - {concept} score", 0.0, 1.0,
                                  default, 0.05, key=f"{name}_{concept}")
                results[concept] = (score, 5)
            profiles.append(build_profile(name, results))
    for column, profile in zip(columns, profiles):
        with column:
            _show_profile(profile)

    st.divider()
    st.markdown("### Before and after: same student improves")
    demo = before_after_demo()
    st.caption(demo["note"])
    improving = demo["improving_student"]
    columns = st.columns(2)
    with columns[0]:
        st.markdown("**Before**")
        st.metric("Progress", f"{improving['before']['profile']['progress']:.0%}")
        st.dataframe(pd.DataFrame(improving["before"]["recommendations"]),
                     hide_index=True, width="stretch")
    with columns[1]:
        st.markdown("**After**")
        st.metric("Progress", f"{improving['after']['profile']['progress']:.0%}")
        st.dataframe(pd.DataFrame(improving["after"]["recommendations"]),
                     hide_index=True, width="stretch")
    st.write(
        "Before: beginner revision targeting weak concepts. After: advanced "
        "problems and progression. That change in recommendation, driven by "
        "the student's own learning data, is the effect of Learning DNA "
        "beyond the required models, agent and graph."
    )
