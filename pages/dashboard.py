"""Dashboard: LectureLab landing page with requirement map and journey."""

import pandas as pd
import streamlit as st

from agent.journey import journey_summary
from pages.ui import SECTION_META, card, flow, go_to, hero

SECTIONS = [
    ("Lecture Generator",
     "Turn a topic, PDF or PowerPoint into notes, slides, a teaching "
     "script, a diagram, a scored quiz and exercises - with downloads."),
    ("AI Prediction",
     "Student-outcome classification plus two Linear "
     "Regression score predictors, evaluated on real datasets."),
    ("Learning Agent",
     "Playable Adaptive Learning Agent that simplifies, "
     "practises, revises or advances from your current mastery."),
    ("Knowledge Graph",
     "Neo4j Lecture Knowledge Graph: nodes, relationships, "
     "properties and three queries, including a multi-hop recommendation."),
    ("Learning DNA",
     "Original extension: a personalised profile whose "
     "recommendations genuinely change with your performance."),
]

REQUIREMENTS = [
    {"Component": "Basic prediction model",
     "Where": "AI Prediction → Classification",
     "Evidence": "Inputs/target, accuracy + macro F1, confusion matrix, "
                 "new-student probabilities"},
    {"Component": "Two Linear Regression models",
     "Where": "AI Prediction → Regressions A & B",
     "Evidence": "MAE + R² for each, comparison, live predictions"},
    {"Component": "Agent game / simulation",
     "Where": "Learning Agent",
     "Evidence": "State-based decisions in struggling + high-performing "
                 "situations, with reasons"},
    {"Component": "Graph database",
     "Where": "Knowledge Graph",
     "Evidence": "Nodes/relationships/properties + 3 queries incl. multi-hop"},
    {"Component": "Original extension",
     "Where": "Learning DNA",
     "Evidence": "Personalised recommendations + before/after effect"},
]


def _journey_panel() -> None:
    results = st.session_state.get("journey_results") or {}
    quiz = st.session_state.get("quiz_result")
    agent_state = None
    if "agent_session" in st.session_state:
        agent_state = st.session_state["agent_session"].state.snapshot()
    summary = journey_summary(results, quiz, agent_state)

    st.markdown("### 🧭 Your learning journey")
    flow(["Lecture quiz", "Learning DNA profile", "Adaptive Agent",
          "Knowledge Graph recommendation"])
    if not summary["has_profile"] and not quiz and not agent_state:
        st.info("No journey data yet in this session. Open **Lecture "
                "Generator**, generate a package and submit the quiz - your "
                "score will build a Learning DNA profile, set the agent's "
                "starting mastery, and choose a graph concept to revise. "
                "(Your profile is saved locally on this machine and restored "
                "when you reopen the app.)")
        st.button("Start in Lecture Generator", type="primary",
                  on_click=go_to, args=("Lecture Generator",))
        return

    columns = st.columns(4)
    columns[0].metric("Quiz score",
                      f"{summary['quiz_percentage']:.0f}%"
                      if summary["quiz_percentage"] is not None else "—")
    columns[1].metric("Profile progress", f"{summary['progress']:.0%}")
    columns[2].metric("Recommended difficulty",
                      summary["recommended_difficulty"].title())
    columns[3].metric("Revise first", summary["weakest_concept"] or "—")
    if agent_state:
        st.caption(f"Agent so far: {agent_state['attempts']} attempts · "
                   f"score {agent_state['score']} · accuracy "
                   f"{agent_state['accuracy']:.0%} · progress "
                   f"{agent_state['progress']:.0%}")
    if summary["recommendations"]:
        top = summary["recommendations"][0]
        st.success(f"Next step: **{top['action'].replace('_', ' ')}** for "
                   f"**{top['concept']}** ({top['difficulty']}). {top['reason']}")
    buttons = st.columns(3)
    buttons[0].button("View Learning DNA", on_click=go_to,
                      args=("Learning DNA",), width="stretch")
    buttons[1].button("Play Learning Agent", on_click=go_to,
                      args=("Learning Agent",), width="stretch")
    buttons[2].button("Open Knowledge Graph", on_click=go_to,
                      args=("Knowledge Graph",), width="stretch")


def render(mode: str) -> None:
    hero(
        "LectureLab",
        "From learning material to a complete learning experience: generate "
        "a lecture package, predict student outcomes with real models, learn "
        "with an adaptive agent, explore knowledge as a graph, and get "
        "personalised Learning DNA recommendations.",
        [f"{mode} mode", "CSC262 Artificial Intelligence", "Local desktop app",
         "Runs locally · VS Code / PyCharm"],
    )

    metrics = st.columns(5)
    metrics[0].metric("Datasets", "3", "11,680 rows total")
    metrics[1].metric("Models", "3", "1 + 2 regressions")
    metrics[2].metric("Agent scenarios", "2", "State-based")
    metrics[3].metric("Graph nodes", "28", "48 relationships")
    metrics[4].metric("Extension", "DNA", "Before / after")

    if mode == "Teacher":
        st.info("Teacher mode emphasises teaching flow, lesson objectives, "
                "presentation structure and speaker notes.")
    else:
        st.info("Student mode emphasises understandable explanations, "
                "examples and revision.")

    _journey_panel()

    st.markdown("### Explore the sections")
    columns = st.columns(2)
    for index, (name, description) in enumerate(SECTIONS):
        icon, _kind, badge = SECTION_META[name]
        with columns[index % 2]:
            card(icon, name, description, badge)
            st.button(f"Open {name}", key=f"open_{name}", on_click=go_to,
                      args=(name,), width="stretch")

    st.markdown("### How LectureLab is organised")
    st.dataframe(pd.DataFrame(REQUIREMENTS), hide_index=True, width="stretch")
    st.caption("All model metrics are computed live from the included real "
               "datasets (seed 42); nothing is hardcoded. Knowledge Graph "
               "results appear only when a real local Neo4j is connected.")
