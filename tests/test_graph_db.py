"""Tests for the Neo4j Lecture Knowledge Graph module.

These tests do NOT require a live Neo4j: they validate the Cypher text,
the sample-data integrity, and graceful connection failure. Live query
execution is demonstrated in the app once Neo4j Desktop is running.
"""

import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from graph_db import connection, queries, setup

GRAPH_DIR = Path(__file__).resolve().parent.parent / "graph_db"


def relationship_types_in(cypher: str) -> set:
    return set(re.findall(r":([A-Z_]+)", cypher))


class TestQueries(unittest.TestCase):
    def test_q1_prerequisites_is_parameterised(self):
        self.assertIn("$concept_name", queries.PREREQUISITES_QUERY)
        self.assertIn("REQUIRES", queries.PREREQUISITES_QUERY)
        self.assertIn("Concept", queries.PREREQUISITES_QUERY)

    def test_q2_struggling_students_is_parameterised(self):
        self.assertIn("$concept_name", queries.STRUGGLING_STUDENTS_QUERY)
        self.assertIn("STRUGGLES_WITH", queries.STRUGGLING_STUDENTS_QUERY)
        self.assertIn("score", queries.STRUGGLING_STUDENTS_QUERY)

    def test_q3_is_genuine_multi_hop(self):
        types = relationship_types_in(queries.RECOMMEND_LECTURES_QUERY)
        # At least three distinct relationship types traversed.
        self.assertGreaterEqual(len(types), 3)
        for expected in ["STRUGGLES_WITH", "REQUIRES", "COVERS", "CONTAINS"]:
            self.assertIn(expected, types)
        self.assertIn("$student_id", queries.RECOMMEND_LECTURES_QUERY)

    def test_no_user_input_interpolation(self):
        for query in [queries.PREREQUISITES_QUERY,
                      queries.STRUGGLING_STUDENTS_QUERY,
                      queries.RECOMMEND_LECTURES_QUERY]:
            self.assertNotIn("{concept_name}", query)
            self.assertNotIn("%s", query)

    def test_explanations_exist(self):
        self.assertEqual(set(queries.QUERY_EXPLANATIONS),
                         {"prerequisites", "struggling_students", "recommend_lectures"})


class TestSampleDataIntegrity(unittest.TestCase):
    def test_every_relationship_endpoint_exists(self):
        node_keys = {(node["label"], node["id"]) for node in setup.NODES}
        for rel in setup.RELATIONSHIPS:
            self.assertIn((rel["from_label"], rel["from_id"]), node_keys, rel)
            self.assertIn((rel["to_label"], rel["to_id"]), node_keys, rel)

    def test_node_ids_unique_per_label(self):
        keys = [(node["label"], node["id"]) for node in setup.NODES]
        self.assertEqual(len(keys), len(set(keys)))

    def test_required_labels_and_relationships_present(self):
        self.assertTrue(
            {"Student", "Teacher", "Course", "Lecture", "Concept",
             "Quiz", "Question"} <= set(setup.NODE_LABELS))
        self.assertTrue(
            {"ENROLLED_IN", "TEACHES", "CONTAINS", "COVERS", "REQUIRES",
             "HAS_QUIZ", "CONTAINS_QUESTION", "STRUGGLES_WITH", "MASTERED"}
            <= set(setup.RELATIONSHIP_TYPES))

    def test_agent_concepts_and_prerequisites_present(self):
        concept_names = {node["properties"]["name"] for node in setup.NODES
                         if node["label"] == "Concept"}
        for name in ["Linear Regression", "Classification", "Graph Databases",
                     "Intelligent Agents", "Basic Statistics",
                     "Python Basics", "Data Preprocessing"]:
            self.assertIn(name, concept_names)

    def test_struggles_with_has_score(self):
        for rel in setup.RELATIONSHIPS:
            if rel["type"] == "STRUGGLES_WITH":
                self.assertIn("score", rel["properties"])

    def test_every_concept_with_prerequisite_is_covered_by_a_lecture(self):
        covered = {rel["to_id"] for rel in setup.RELATIONSHIPS
                   if rel["type"] == "COVERS"}
        prerequisites = {rel["to_id"] for rel in setup.RELATIONSHIPS
                         if rel["type"] == "REQUIRES"}
        # Multi-hop recommendations need a lecture for each prerequisite.
        self.assertTrue(prerequisites <= covered)

    def test_constraints_cover_all_labels(self):
        statements = setup.constraint_statements()
        self.assertEqual(len(statements), len(setup.NODE_LABELS))
        for statement in statements:
            self.assertIn("IF NOT EXISTS", statement)
            self.assertIn("IS UNIQUE", statement)


class TestConnectionGracefulFailure(unittest.TestCase):
    def test_no_password_fails_gracefully(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(connection, "_read_env_file", return_value={}):
            ok, message = connection.check_connection()
        self.assertFalse(ok)
        self.assertIn("not available", message)
        self.assertIn("NEO4J_PASSWORD", message)

    def test_get_driver_without_password_raises_clear_error(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(connection, "_read_env_file", return_value={}):
            with self.assertRaises(ConnectionError):
                connection.get_driver()

    def test_no_hardcoded_password_in_source(self):
        source = (GRAPH_DIR / "connection.py").read_text()
        self.assertNotRegex(source, r'password\s*=\s*["\'][^"\']+["\']')


class TestCypherFiles(unittest.TestCase):
    def test_cypher_files_exist_and_match_python(self):
        for name in ["schema.cypher", "setup.cypher", "queries.cypher"]:
            self.assertTrue((GRAPH_DIR / name).exists(), name)
        queries_cypher = (GRAPH_DIR / "queries.cypher").read_text()
        for fragment in ["REQUIRES", "STRUGGLES_WITH", "COVERS", "CONTAINS",
                         "$concept_name", "$student_id"]:
            self.assertIn(fragment, queries_cypher)
        setup_cypher = (GRAPH_DIR / "setup.cypher").read_text()
        self.assertIn("MERGE", setup_cypher)
        self.assertIn("Linear Regression", setup_cypher)


if __name__ == "__main__":
    unittest.main()
