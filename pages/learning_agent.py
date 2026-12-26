"""Learning Agent: playable Adaptive Learning Agent."""

import pandas as pd
import streamlit as st

from agent.journey import (agent_mastery_from_results, merge_results,
                           results_from_agent_state, save_journey_results)
from agent.scenarios import scenario_descriptions, start_scenario
from pages.ui import TEAL, go_to, section_header


def _show_state(state: dict) -> None:
    columns = st.columns(5)
    columns[0].metric("Current concept", state["current_concept"])
    columns[1].metric("Mastery", f"{state['current_mastery']:.0%}")
    columns[2].metric("Score", state["score"])
    columns[3].metric("Attempts", state["attempts"])
    columns[4].metric("Accuracy", f"{state['accuracy']:.0%}")
    st.progress(state["progress"], text=f"Learning progress {state['progress']:.0%}")
    st.write(f"**Difficulty:** {state['difficulty']}  ·  "
             f"**Agent action:** `{state['action']}`  ·  "
             f"**Streak:** {state['consecutive_correct']} correct / "
             f"{state['consecutive_wrong']} wrong")
    st.info(f"Why this action? {state['reason']}")
    with st.expander("State table + mastery by concept"):
        st.dataframe(pd.DataFrame([
            {"State item": "Current concept", "Value": state["current_concept"]},
            {"State item": "Difficulty", "Value": state["difficulty"]},
            {"State item": "Agent action", "Value": state["action"]},
            {"State item": "Score", "Value": str(state["score"])},
            {"State item": "Attempts", "Value": str(state["attempts"])},
            {"State item": "Correct", "Value": str(state["correct"])},
            {"State item": "Accuracy", "Value": f"{state['accuracy']:.0%}"},
            {"State item": "Progress (mean mastery)",
             "Value": f"{state['progress']:.0%}"},
        ]), hide_index=True, width="stretch")
        mastery = pd.DataFrame(
            [{"Concept": concept, "Mastery": mastery}
             for concept, mastery in state["mastery"].items()])
        st.bar_chart(mastery.set_index("Concept"), color=TEAL, height=240)
        for concept, value in state["mastery"].items():
            st.write(f"{concept}: {value:.0%}")
            st.progress(value)


def _show_history(state: dict) -> None:
    history = state.get("history") or []
    st.markdown("### Decision history")
    if not history:
        st.caption("Answer a question and the agent's state, action and "
                   "reason for every step will appear here.")
        return
    frame = pd.DataFrame([{
        "Step": index + 1,
        "Concept": record["concept"],
        "Difficulty": record["difficulty"],
        "Correct": "Yes" if record["was_correct"] else "No",
        "Mastery after": record["mastery_after"],
        "Score after": record["score_after"],
        "Progress after": record.get("progress_after"),
        "Next action": record["next_action"],
    } for index, record in enumerate(history)])
    chart = frame.set_index("Step")[["Mastery after", "Progress after"]]
    st.line_chart(chart, height=260)
    st.dataframe(frame, hide_index=True, width="stretch")
    with st.expander("Decision-reason trace (why the agent acted)"):
        for index, record in enumerate(history, start=1):
            st.markdown(
                f"**Step {index} · {record['concept']} · "
                f"{'correct' if record['was_correct'] else 'wrong'}** → "
                f"`{record['next_action']}` — {record['next_reason']}")


def render(mode: str) -> None:
    section_header(
        "🤖", "Adaptive Learning Agent",
        "You are the student. The agent observes your answers (percepts), "
        "updates its state (concept, mastery, score, attempts, progress, "
        "difficulty), and chooses its next action using transparent rules. "
        "It is not a fixed sequence: your answers change what it does next.",
        "Interactive simulation · two situations")
    st.markdown(
        "**Percepts:** your answers · **State:** mastery/score/attempts · "
        "**Actions:** simplify, explain, easier practice, revise, normal / "
        "advanced question, advance · **Goal:** raise mastery.")

    descriptions = scenario_descriptions()
    comparison = pd.DataFrame([
        {"Situation": descriptions["struggling"]["title"],
         "Starting mastery": "20%", "Expected agent behaviour":
         "Explain/simplify, easy practice, revise after repeated mistakes"},
        {"Situation": descriptions["high_performing"]["title"],
         "Starting mastery": "80%", "Expected agent behaviour":
         "Advanced questions, then advance to the next concept"},
    ])
    st.dataframe(comparison, hide_index=True, width="stretch")

    journey = st.session_state.get("journey_results") or {}
    options = list(descriptions.keys())
    if journey:
        options = options + ["personalised"]
    labels = {key: descriptions[key]["title"] for key in descriptions}
    labels["personalised"] = "Personalised - from my quiz / Learning DNA profile"
    scenario = st.selectbox("Scenario", options,
                            format_func=lambda key: labels[key])
    if scenario in descriptions:
        st.caption(descriptions[scenario]["description"])
    else:
        mastery = agent_mastery_from_results(journey)
        st.caption("Starting mastery from your session profile: "
                   + ", ".join(f"{c} {v:.0%}" for c, v in mastery.items()))

    columns = st.columns(2)
    if columns[0].button("Start scenario", type="primary", width="stretch") or \
            "agent_session" not in st.session_state:
        if scenario == "personalised":
            session = start_scenario(
                scenario, mastery_by_concept=agent_mastery_from_results(journey))
        else:
            session = start_scenario(scenario)
        st.session_state["agent_session"] = session
        st.session_state["agent_scenario"] = scenario
        st.session_state.pop("agent_feedback", None)
    if columns[1].button("Reset / restart", width="stretch"):
        current = st.session_state.get("agent_scenario", scenario)
        if current == "personalised":
            session = start_scenario(
                current, mastery_by_concept=agent_mastery_from_results(journey))
        else:
            session = start_scenario(current)
        st.session_state["agent_session"] = session
        st.session_state.pop("agent_feedback", None)

    session = st.session_state["agent_session"]
    state = session.state.snapshot()
    _show_state(state)

    explanation = session.get_explanation_text()
    if explanation:
        with st.container(border=True):
            st.markdown("**Agent explanation**")
            st.write(explanation)

    question = session.get_current_question()
    st.markdown(f"### Question ({question.difficulty}) — {question.concept}")
    st.write(question.text)
    choice = st.radio("Your answer", question.options, key="agent_choice")
    if st.button("Submit answer", type="primary"):
        result = session.submit_answer(question.options.index(choice))
        st.session_state["agent_feedback"] = result
        # Connected flow: agent mastery feeds the Learning DNA profile.
        st.session_state["journey_results"] = merge_results(
            st.session_state.get("journey_results"),
            results_from_agent_state(session.state.snapshot()))
        save_journey_results(st.session_state["journey_results"])
        st.rerun()

    feedback = st.session_state.get("agent_feedback")
    if feedback:
        if feedback["was_correct"]:
            st.success(feedback["feedback"])
        else:
            st.error(feedback["feedback"])
        st.write(feedback["explanation"])
        st.write(f"Next agent action: `{feedback['next_action']}` — "
                 f"{feedback['next_reason']}")

    _show_history(session.state.snapshot())
    buttons = st.columns(2)
    buttons[0].button("See updated Learning DNA", on_click=go_to,
                      args=("Learning DNA",), width="stretch")
    buttons[1].button("Graph recommendation", on_click=go_to,
                      args=("Knowledge Graph",), width="stretch")
