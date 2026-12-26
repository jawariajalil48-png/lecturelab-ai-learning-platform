"""Three required Cypher queries for the Lecture Knowledge Graph.

Q1  Prerequisites for a selected concept (direct and indirect).
Q2  Students struggling with a selected concept (with their scores).
Q3  Multi-hop recommendation: for a student, follow
        Student -STRUGGLES_WITH-> Concept -REQUIRES-> Prerequisite
        <-COVERS- Lecture <-CONTAINS- Course
    to recommend lectures that teach the prerequisites of the concepts
    the student is struggling with. This genuinely traverses four
    relationship types - the kind of question a graph database answers
    naturally and a relational database answers with several joins.

All queries are parameterised ($concept_name, $student_id): user input is
never pasted into the Cypher text. Functions return a list of dicts from
the real Neo4j result; nothing is hardcoded.
"""

PREREQUISITES_QUERY = """
MATCH (concept:Concept {name: $concept_name})-[path:REQUIRES*1..3]->(prerequisite:Concept)
RETURN prerequisite.id AS prerequisite_id,
       prerequisite.name AS prerequisite,
       prerequisite.difficulty AS difficulty,
       min(length(path)) AS depth
ORDER BY depth, prerequisite
"""

STRUGGLING_STUDENTS_QUERY = """
MATCH (student:Student)-[struggle:STRUGGLES_WITH]->(concept:Concept {name: $concept_name})
RETURN student.id AS student_id,
       student.name AS student,
       concept.name AS concept,
       struggle.score AS score,
       struggle.attempts AS attempts,
       struggle.since AS since
ORDER BY score ASC
"""

# Genuine multi-hop query: STRUGGLES_WITH -> REQUIRES -> COVERS -> CONTAINS
RECOMMEND_LECTURES_QUERY = """
MATCH (student:Student {id: $student_id})
      -[struggle:STRUGGLES_WITH]->(concept:Concept)
      -[:REQUIRES]->(prerequisite:Concept)
      <-[:COVERS]-(lecture:Lecture)
      <-[:CONTAINS]-(course:Course)
WHERE NOT (student)-[:MASTERED]->(prerequisite)
RETURN student.name AS student,
       concept.name AS struggling_concept,
       struggle.score AS struggle_score,
       prerequisite.name AS prerequisite_to_revise,
       lecture.id AS lecture_id,
       lecture.title AS recommended_lecture,
       course.code AS course
ORDER BY struggle_score ASC, struggling_concept, prerequisite_to_revise
"""

QUERY_EXPLANATIONS = {
    "prerequisites": (
        "Follows REQUIRES relationships from the selected concept to its "
        "prerequisites, up to three hops, so indirect prerequisites "
        "(prerequisites of prerequisites) are included with their depth."
    ),
    "struggling_students": (
        "Finds every student with a STRUGGLES_WITH relationship to the "
        "selected concept, showing the quiz score and attempts stored on "
        "that relationship, weakest score first."
    ),
    "recommend_lectures": (
        "Multi-hop: starts at the student, follows STRUGGLES_WITH to weak "
        "concepts, REQUIRES to their prerequisites, then backwards along "
        "COVERS to lectures teaching those prerequisites and CONTAINS to "
        "their course. Prerequisites the student has already MASTERED are "
        "excluded, so the recommendation is personalised."
    ),
}

CONCEPT_NAMES = [
    "Python Basics", "Basic Statistics", "Data Preprocessing",
    "Linear Regression", "Classification", "Search Algorithms",
    "Intelligent Agents", "Graph Databases",
]


def _run(driver, query: str, **parameters) -> list[dict]:
    """Execute one parameterised query and return rows as dicts."""
    with driver.session() as session:
        result = session.run(query, **parameters)
        return [record.data() for record in result]


def prerequisites_for_concept(driver, concept_name: str) -> list[dict]:
    """Q1: direct and indirect prerequisites of a concept, with depth."""
    return _run(driver, PREREQUISITES_QUERY, concept_name=concept_name)


def students_struggling_with(driver, concept_name: str) -> list[dict]:
    """Q2: students struggling with a concept, weakest score first."""
    return _run(driver, STRUGGLING_STUDENTS_QUERY, concept_name=concept_name)


def recommend_lectures_for_student(driver, student_id: str) -> list[dict]:
    """Q3 (multi-hop): lectures covering prerequisites of weak concepts."""
    return _run(driver, RECOMMEND_LECTURES_QUERY, student_id=student_id)
