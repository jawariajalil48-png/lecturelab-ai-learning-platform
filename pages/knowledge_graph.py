"""Knowledge Graph: real Neo4j Lecture Knowledge Graph."""

import pandas as pd
import streamlit as st

from agent.journey import recommended_graph_concept, weakest_concept
from graph_db import queries
from graph_db.connection import check_connection, get_driver, get_settings
from graph_db.schema_info import (
    offline_lecture_preview,
    prerequisite_chain,
    schema_summary,
)
from graph_db.setup import NODES, initialize_graph
from pages.ui import flow, section_header

SETUP_STEPS = [
    "Install **Neo4j Desktop** (free) from neo4j.com.",
    "Create a local DBMS and set its password yourself — never share it.",
    "Start the DBMS (default address `bolt://localhost:7687`).",
    "In the LectureLab folder, copy `.env.example` to `.env` and set "
    "`NEO4J_PASSWORD` to your DBMS password.",
    "Restart LectureLab (`streamlit run app.py`).",
    "Here: **Check connection → Initialise graph → run Queries 1, 2 and 3**.",
]


def _schema_panel() -> None:
    summary = schema_summary()
    st.markdown("### Graph schema (visible before connecting)")
    metrics = st.columns(4)
    metrics[0].metric("Nodes", summary["total_nodes"])
    metrics[1].metric("Relationships", summary["total_relationships"])
    metrics[2].metric("Node labels", len(summary["node_counts"]))
    metrics[3].metric("Relationship types", len(summary["relationship_counts"]))
    left, right = st.columns(2)
    with left:
        st.markdown("**Node labels + properties**")
        st.dataframe(pd.DataFrame([
            {"Label": label, "Count": count,
             "Properties": ", ".join(summary["node_properties"][label])}
            for label, count in summary["node_counts"].items()
        ]), hide_index=True, width="stretch")
    with right:
        st.markdown("**Relationship types + properties**")
        st.dataframe(pd.DataFrame([
            {"Relationship": rel_type, "Count": count,
             "Properties": ", ".join(
                 summary["relationship_properties"][rel_type]) or "—"}
            for rel_type, count in summary["relationship_counts"].items()
        ]), hide_index=True, width="stretch")
    flow(["Student", "STRUGGLES_WITH", "Concept", "REQUIRES",
          "Prerequisite", "← COVERS — Lecture", "← CONTAINS — Course"])
    st.caption("That path is the multi-hop Query 3 traversal.")


def render(mode: str) -> None:
    section_header(
        "🕸️", "Lecture Knowledge Graph",
        "A Neo4j graph of students, teachers, courses, lectures, concepts, "
        "quizzes and questions — with properties such as IDs, difficulty, "
        "scores and dates, and three meaningful Cypher queries.",
        "Neo4j graph · 1 multi-hop query")

    journey = st.session_state.get("journey_results") or {}
    recommended = recommended_graph_concept(journey)
    if journey:
        st.success(f"From your learning profile, revise **{recommended}** "
                   f"first (weakest concept: {weakest_concept(journey)}). "
                   "The offline preview below shows its prerequisite path; "
                   "live rows come from Neo4j Query 3 after connecting.")

    _schema_panel()

    st.markdown("### Connect to Neo4j (live results)")
    settings = get_settings()
    status = st.columns(3)
    status[0].metric("Configured URI", settings["uri"])
    status[1].metric("User", settings["user"])
    status[2].metric("Password in .env",
                     "Set" if settings["password"] else "Not set")
    with st.expander("Step-by-step Neo4j setup", expanded=not settings["password"]):
        for index, step in enumerate(SETUP_STEPS, start=1):
            st.markdown(f"{index}. {step}")
        st.caption("No query results are shown until a real Neo4j returns "
                   "them — nothing on this page is faked.")

    if st.button("Check connection", type="primary"):
        connected, message = check_connection()
        st.session_state["neo4j_connected"] = connected
        st.session_state["neo4j_message"] = message
    if "neo4j_message" in st.session_state:
        if st.session_state["neo4j_connected"]:
            st.success(st.session_state["neo4j_message"])
        else:
            st.warning(st.session_state["neo4j_message"])

    connected = st.session_state.get("neo4j_connected", False)
    if connected and st.button("Initialise graph (create nodes + relationships)"):
        try:
            driver = get_driver()
            try:
                summary = initialize_graph(driver)
            finally:
                driver.close()
            st.success(f"Graph initialised: {summary['nodes']} nodes, "
                       f"{summary['relationships']} relationships.")
        except Exception as error:  # show the real error, never fake success
            st.error(f"Initialisation failed: {error}")

    st.divider()
    default_concept = recommended if recommended in queries.CONCEPT_NAMES \
        else "Linear Regression"
    concept = st.selectbox(
        "Concept", queries.CONCEPT_NAMES,
        index=queries.CONCEPT_NAMES.index(default_concept), key="kg_concept")
    students = [node for node in NODES if node["label"] == "Student"]
    student_id = st.selectbox(
        "Student", [node["id"] for node in students],
        format_func=lambda sid: f"{sid} — " + next(
            node["properties"]["name"] for node in students if node["id"] == sid))

    st.markdown("### Offline prerequisite preview (setup data, not Neo4j)")
    chain = prerequisite_chain(concept)
    preview = offline_lecture_preview(concept)
    if chain:
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Prerequisites of {concept}**")
            st.dataframe(pd.DataFrame(chain), hide_index=True, width="stretch")
        with right:
            st.markdown("**Lectures covering those prerequisites**")
            if preview:
                st.dataframe(pd.DataFrame(preview), hide_index=True,
                             width="stretch")
            else:
                st.caption("No setup lecture covers these prerequisites.")
    else:
        st.caption(f"{concept} has no prerequisites in the setup graph.")
    st.caption("Preview derived from graph_db/setup.py — the same data "
               "Initialise graph writes. Live query rows below come only "
               "from a connected Neo4j.")

    query_specs = [
        ("Query 1 - Prerequisites for a concept", queries.PREREQUISITES_QUERY,
         queries.QUERY_EXPLANATIONS["prerequisites"],
         lambda driver: queries.prerequisites_for_concept(driver, concept)),
        ("Query 2 - Students struggling with a concept",
         queries.STRUGGLING_STUDENTS_QUERY,
         queries.QUERY_EXPLANATIONS["struggling_students"],
         lambda driver: queries.students_struggling_with(driver, concept)),
        ("Query 3 - Multi-hop lecture recommendation",
         queries.RECOMMEND_LECTURES_QUERY,
         queries.QUERY_EXPLANATIONS["recommend_lectures"],
         lambda driver: queries.recommend_lectures_for_student(driver, student_id)),
    ]
    for title, cypher, explanation, run in query_specs:
        st.markdown(f"### {title}")
        st.write(explanation)
        with st.expander("Cypher (parameterised)"):
            st.code(cypher, language="cypher")
        if st.button(f"Run {title.split(' - ')[0]}", disabled=not connected,
                     type="primary" if connected else "secondary"):
            try:
                driver = get_driver()
                try:
                    rows = run(driver)
                finally:
                    driver.close()
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True,
                                 width="stretch")
                else:
                    st.info("Query ran successfully and returned no rows. "
                            "Initialise the graph first if you have not yet.")
            except Exception as error:
                st.error(f"Query failed: {error}")
    if not connected:
        st.caption("Run buttons enable after a successful connection check. "
                   "The same Cypher is in graph_db/queries.cypher for "
                   "Neo4j Browser.")
