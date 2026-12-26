"""Sample data and graph initialisation for the Lecture Knowledge Graph.

The graph models how LectureLab content connects:
students enrol in courses, a teacher teaches a course, courses contain
lectures, lectures cover concepts and have quizzes with questions, and
concepts require prerequisite concepts. Students struggle with or have
mastered concepts, with scores stored on those relationships.

Concept names match the Adaptive Learning Agent topics (Linear Regression,
Classification, Graph Databases, Intelligent Agents) plus prerequisites
(Python Basics, Basic Statistics, Data Preprocessing, Search Algorithms).

All writes use parameterised Cypher MERGE statements, so running
initialize_graph() twice does not create duplicates.
"""

# ---------------------------------------------------------------------------
# Sample nodes: label, unique id, properties
# ---------------------------------------------------------------------------
NODES = [
    # Students
    {"label": "Student", "id": "S001", "properties": {"name": "Ayesha Khan", "programme": "BS Software Engineering", "semester": 4}},
    {"label": "Student", "id": "S002", "properties": {"name": "Bilal Ahmed", "programme": "BS Software Engineering", "semester": 4}},
    {"label": "Student", "id": "S003", "properties": {"name": "Fatima Noor", "programme": "BS Software Engineering", "semester": 4}},
    {"label": "Student", "id": "S004", "properties": {"name": "Hamza Tariq", "programme": "BS Software Engineering", "semester": 4}},
    # Teacher
    {"label": "Teacher", "id": "T001", "properties": {"name": "Waqas Ali", "title": "Instructor", "department": "Software Engineering"}},
    # Courses
    {"label": "Course", "id": "CSC262", "properties": {"title": "Artificial Intelligence", "code": "CSC262", "credits": 3}},
    {"label": "Course", "id": "CSC101", "properties": {"title": "Programming Fundamentals", "code": "CSC101", "credits": 3}},
    # Concepts (difficulty is a property; prerequisites are REQUIRES edges)
    {"label": "Concept", "id": "C-PY", "properties": {"name": "Python Basics", "difficulty": "Beginner", "description": "Variables, loops, functions and basic data structures in Python."}},
    {"label": "Concept", "id": "C-STAT", "properties": {"name": "Basic Statistics", "difficulty": "Beginner", "description": "Mean, variance, correlation and simple probability."}},
    {"label": "Concept", "id": "C-PREP", "properties": {"name": "Data Preprocessing", "difficulty": "Intermediate", "description": "Cleaning data, handling missing values and encoding categories."}},
    {"label": "Concept", "id": "C-LR", "properties": {"name": "Linear Regression", "difficulty": "Intermediate", "description": "Predicting a numerical target with a linear model."}},
    {"label": "Concept", "id": "C-CLS", "properties": {"name": "Classification", "difficulty": "Intermediate", "description": "Predicting a category label, evaluated with accuracy and F1."}},
    {"label": "Concept", "id": "C-SEARCH", "properties": {"name": "Search Algorithms", "difficulty": "Intermediate", "description": "State spaces, BFS, DFS and heuristic search."}},
    {"label": "Concept", "id": "C-AGENT", "properties": {"name": "Intelligent Agents", "difficulty": "Advanced", "description": "Agents that perceive state and choose actions to reach a goal."}},
    {"label": "Concept", "id": "C-GRAPH", "properties": {"name": "Graph Databases", "difficulty": "Advanced", "description": "Nodes, relationships and multi-hop Cypher queries in Neo4j."}},
    # Lectures
    {"label": "Lecture", "id": "L001", "properties": {"title": "Python Refresher for AI", "week": 1, "duration_minutes": 60}},
    {"label": "Lecture", "id": "L002", "properties": {"title": "Statistics You Actually Need", "week": 2, "duration_minutes": 60}},
    {"label": "Lecture", "id": "L003", "properties": {"title": "Preparing Data for Models", "week": 3, "duration_minutes": 75}},
    {"label": "Lecture", "id": "L004", "properties": {"title": "Linear Regression in Practice", "week": 4, "duration_minutes": 75}},
    {"label": "Lecture", "id": "L005", "properties": {"title": "Classification and Evaluation", "week": 5, "duration_minutes": 75}},
    {"label": "Lecture", "id": "L006", "properties": {"title": "Search and Intelligent Agents", "week": 6, "duration_minutes": 90}},
    {"label": "Lecture", "id": "L007", "properties": {"title": "Knowledge Graphs with Neo4j", "week": 7, "duration_minutes": 90}},
    # Quizzes and questions
    {"label": "Quiz", "id": "QZ001", "properties": {"title": "Linear Regression Quiz", "difficulty": "Intermediate", "total_marks": 10}},
    {"label": "Quiz", "id": "QZ002", "properties": {"title": "Classification Quiz", "difficulty": "Intermediate", "total_marks": 10}},
    {"label": "Question", "id": "QN001", "properties": {"text": "What does MAE measure in a regression model?", "difficulty": "Beginner", "marks": 2}},
    {"label": "Question", "id": "QN002", "properties": {"text": "Why must preprocessing be fitted on training data only?", "difficulty": "Intermediate", "marks": 3}},
    {"label": "Question", "id": "QN003", "properties": {"text": "What is the difference between precision and recall?", "difficulty": "Intermediate", "marks": 3}},
    {"label": "Question", "id": "QN004", "properties": {"text": "Why is macro F1 useful for imbalanced classes?", "difficulty": "Advanced", "marks": 2}},
]

# ---------------------------------------------------------------------------
# Sample relationships: type, from (label, id), to (label, id), properties
# ---------------------------------------------------------------------------
def _rel(rel_type, from_label, from_id, to_label, to_id, properties=None):
    return {
        "type": rel_type,
        "from_label": from_label, "from_id": from_id,
        "to_label": to_label, "to_id": to_id,
        "properties": properties or {},
    }


RELATIONSHIPS = [
    # Enrolment and teaching
    _rel("ENROLLED_IN", "Student", "S001", "Course", "CSC262", {"enrolled_on": "2026-09-01"}),
    _rel("ENROLLED_IN", "Student", "S002", "Course", "CSC262", {"enrolled_on": "2026-09-01"}),
    _rel("ENROLLED_IN", "Student", "S003", "Course", "CSC262", {"enrolled_on": "2026-09-01"}),
    _rel("ENROLLED_IN", "Student", "S004", "Course", "CSC262", {"enrolled_on": "2026-09-01"}),
    _rel("TEACHES", "Teacher", "T001", "Course", "CSC262"),
    _rel("TEACHES", "Teacher", "T001", "Course", "CSC101"),
    # Course contains lectures
    _rel("CONTAINS", "Course", "CSC262", "Lecture", "L001"),
    _rel("CONTAINS", "Course", "CSC262", "Lecture", "L002"),
    _rel("CONTAINS", "Course", "CSC262", "Lecture", "L003"),
    _rel("CONTAINS", "Course", "CSC262", "Lecture", "L004"),
    _rel("CONTAINS", "Course", "CSC262", "Lecture", "L005"),
    _rel("CONTAINS", "Course", "CSC262", "Lecture", "L006"),
    _rel("CONTAINS", "Course", "CSC262", "Lecture", "L007"),
    # Lectures cover concepts (L006 covers two)
    _rel("COVERS", "Lecture", "L001", "Concept", "C-PY"),
    _rel("COVERS", "Lecture", "L002", "Concept", "C-STAT"),
    _rel("COVERS", "Lecture", "L003", "Concept", "C-PREP"),
    _rel("COVERS", "Lecture", "L004", "Concept", "C-LR"),
    _rel("COVERS", "Lecture", "L005", "Concept", "C-CLS"),
    _rel("COVERS", "Lecture", "L006", "Concept", "C-SEARCH"),
    _rel("COVERS", "Lecture", "L006", "Concept", "C-AGENT"),
    _rel("COVERS", "Lecture", "L007", "Concept", "C-GRAPH"),
    # Concept prerequisites: concept REQUIRES prerequisite
    _rel("REQUIRES", "Concept", "C-PREP", "Concept", "C-PY"),
    _rel("REQUIRES", "Concept", "C-PREP", "Concept", "C-STAT"),
    _rel("REQUIRES", "Concept", "C-LR", "Concept", "C-STAT"),
    _rel("REQUIRES", "Concept", "C-LR", "Concept", "C-PREP"),
    _rel("REQUIRES", "Concept", "C-CLS", "Concept", "C-STAT"),
    _rel("REQUIRES", "Concept", "C-CLS", "Concept", "C-PREP"),
    _rel("REQUIRES", "Concept", "C-SEARCH", "Concept", "C-PY"),
    _rel("REQUIRES", "Concept", "C-AGENT", "Concept", "C-SEARCH"),
    _rel("REQUIRES", "Concept", "C-AGENT", "Concept", "C-PY"),
    _rel("REQUIRES", "Concept", "C-GRAPH", "Concept", "C-PY"),
    # Quizzes
    _rel("HAS_QUIZ", "Lecture", "L004", "Quiz", "QZ001"),
    _rel("HAS_QUIZ", "Lecture", "L005", "Quiz", "QZ002"),
    _rel("CONTAINS_QUESTION", "Quiz", "QZ001", "Question", "QN001"),
    _rel("CONTAINS_QUESTION", "Quiz", "QZ001", "Question", "QN002"),
    _rel("CONTAINS_QUESTION", "Quiz", "QZ002", "Question", "QN003"),
    _rel("CONTAINS_QUESTION", "Quiz", "QZ002", "Question", "QN004"),
    # Student progress: struggling (with quiz score) and mastered
    _rel("STRUGGLES_WITH", "Student", "S001", "Concept", "C-LR", {"score": 42, "attempts": 2, "since": "2026-11-10"}),
    _rel("STRUGGLES_WITH", "Student", "S001", "Concept", "C-CLS", {"score": 48, "attempts": 1, "since": "2026-11-17"}),
    _rel("STRUGGLES_WITH", "Student", "S003", "Concept", "C-AGENT", {"score": 45, "attempts": 2, "since": "2026-11-24"}),
    _rel("STRUGGLES_WITH", "Student", "S004", "Concept", "C-LR", {"score": 51, "attempts": 3, "since": "2026-11-10"}),
    _rel("STRUGGLES_WITH", "Student", "S004", "Concept", "C-GRAPH", {"score": 39, "attempts": 1, "since": "2026-12-01"}),
    _rel("MASTERED", "Student", "S001", "Concept", "C-PY", {"score": 88, "mastered_on": "2026-09-20"}),
    _rel("MASTERED", "Student", "S002", "Concept", "C-LR", {"score": 92, "mastered_on": "2026-11-12"}),
    _rel("MASTERED", "Student", "S002", "Concept", "C-CLS", {"score": 90, "mastered_on": "2026-11-19"}),
    _rel("MASTERED", "Student", "S002", "Concept", "C-PY", {"score": 95, "mastered_on": "2026-09-18"}),
    _rel("MASTERED", "Student", "S003", "Concept", "C-PREP", {"score": 85, "mastered_on": "2026-10-05"}),
    _rel("MASTERED", "Student", "S003", "Concept", "C-STAT", {"score": 87, "mastered_on": "2026-09-27"}),
]

NODE_LABELS = sorted({node["label"] for node in NODES})
RELATIONSHIP_TYPES = sorted({rel["type"] for rel in RELATIONSHIPS})

# Labels/types are interpolated into Cypher (they cannot be parameters),
# so they are validated against these whitelists before use.
_ALLOWED_LABELS = set(NODE_LABELS)
_ALLOWED_TYPES = set(RELATIONSHIP_TYPES)


def constraint_statements() -> list[str]:
    """Uniqueness constraints on id for every node label."""
    return [
        f"CREATE CONSTRAINT {label.lower()}_id_unique IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
        for label in NODE_LABELS
    ]


def initialize_graph(driver) -> dict:
    """Create constraints, sample nodes and relationships in Neo4j.

    Idempotent (MERGE), parameterised, returns counts actually written.
    Raises whatever connection error Neo4j returns - callers should use
    connection.check_connection() first and show setup instructions.
    """
    with driver.session() as session:
        for statement in constraint_statements():
            session.run(statement)
        for node in NODES:
            if node["label"] not in _ALLOWED_LABELS:
                raise ValueError(f"Unknown node label: {node['label']}")
            session.run(
                f"MERGE (n:{node['label']} {{id: $id}}) SET n += $properties",
                id=node["id"], properties=node["properties"],
            )
        for rel in RELATIONSHIPS:
            if rel["type"] not in _ALLOWED_TYPES:
                raise ValueError(f"Unknown relationship type: {rel['type']}")
            session.run(
                f"MATCH (a:{rel['from_label']} {{id: $from_id}}), "
                f"(b:{rel['to_label']} {{id: $to_id}}) "
                f"MERGE (a)-[r:{rel['type']}]->(b) SET r += $properties",
                from_id=rel["from_id"], to_id=rel["to_id"],
                properties=rel["properties"],
            )
    return {"nodes": len(NODES), "relationships": len(RELATIONSHIPS)}


def reset_graph(driver) -> None:
    """Delete ALL nodes and relationships. Only for re-initialising the demo."""
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
