"""Offline schema summary derived from the real graph setup data.

These helpers read ``graph_db.setup.NODES`` / ``RELATIONSHIPS`` (the exact
data ``initialize_graph`` writes to Neo4j) so the GUI can show the schema
and a prerequisite-path preview before Neo4j is connected. They are a
preview of the setup data, never presented as live Neo4j query results.
"""

from collections import Counter, defaultdict, deque

from graph_db.setup import NODES, RELATIONSHIPS

_NODE_BY_ID = {node["id"]: node for node in NODES}
_CONCEPT_ID_BY_NAME = {
    node["properties"]["name"]: node["id"]
    for node in NODES if node["label"] == "Concept"
}


def schema_summary() -> dict:
    """Node-label and relationship-type counts plus property examples."""
    node_counts = Counter(node["label"] for node in NODES)
    rel_counts = Counter(rel["type"] for rel in RELATIONSHIPS)
    properties: dict[str, set] = defaultdict(set)
    for node in NODES:
        properties[node["label"]].update(node["properties"].keys())
        properties[node["label"]].add("id")
    rel_properties: dict[str, set] = defaultdict(set)
    for rel in RELATIONSHIPS:
        rel_properties[rel["type"]].update(rel["properties"].keys())
    return {
        "node_counts": dict(sorted(node_counts.items())),
        "relationship_counts": dict(sorted(rel_counts.items())),
        "node_properties": {label: sorted(props)
                            for label, props in sorted(properties.items())},
        "relationship_properties": {
            rel_type: sorted(props)
            for rel_type, props in sorted(rel_properties.items())},
        "total_nodes": len(NODES),
        "total_relationships": len(RELATIONSHIPS),
    }


def _requires_edges() -> dict[str, list[str]]:
    edges: dict[str, list[str]] = defaultdict(list)
    for rel in RELATIONSHIPS:
        if rel["type"] == "REQUIRES":
            edges[rel["from_id"]].append(rel["to_id"])
    return edges


def prerequisite_chain(concept_name: str) -> list[dict]:
    """Breadth-first prerequisites (direct first) from the setup data."""
    start = _CONCEPT_ID_BY_NAME.get(concept_name)
    if start is None:
        return []
    edges = _requires_edges()
    seen = {start}
    queue = deque([(start, 0)])
    chain = []
    while queue:
        node_id, depth = queue.popleft()
        for prerequisite_id in edges.get(node_id, []):
            if prerequisite_id in seen:
                continue
            seen.add(prerequisite_id)
            node = _NODE_BY_ID[prerequisite_id]
            chain.append({
                "prerequisite": node["properties"]["name"],
                "difficulty": node["properties"].get("difficulty", ""),
                "depth": depth + 1,
            })
            queue.append((prerequisite_id, depth + 1))
    return sorted(chain, key=lambda row: (row["depth"], row["prerequisite"]))


def offline_lecture_preview(concept_name: str) -> list[dict]:
    """Lectures covering the concept's prerequisites, from setup data only.

    Mirrors the shape of the live multi-hop Query 3 so students can see
    what the query will traverse; the page labels it as an offline
    preview, and live rows still come only from a connected Neo4j.
    """
    prerequisites = {row["prerequisite"]: row["depth"]
                     for row in prerequisite_chain(concept_name)}
    if not prerequisites:
        return []
    lecture_covers = {}   # lecture_id -> concept name
    course_contains = {}  # lecture_id -> course code
    for rel in RELATIONSHIPS:
        if rel["type"] == "COVERS":
            lecture_covers[rel["from_id"]] = _NODE_BY_ID[rel["to_id"]]["properties"]["name"]
        elif rel["type"] == "CONTAINS":
            course_contains[rel["to_id"]] = _NODE_BY_ID[rel["from_id"]]["properties"].get(
                "code", rel["from_id"])
    rows = []
    for lecture_id, covered in lecture_covers.items():
        if covered in prerequisites:
            lecture = _NODE_BY_ID[lecture_id]
            rows.append({
                "prerequisite_to_revise": covered,
                "depth": prerequisites[covered],
                "recommended_lecture": lecture["properties"]["title"],
                "lecture_id": lecture_id,
                "course": course_contains.get(lecture_id, ""),
            })
    return sorted(rows, key=lambda row: (row["depth"], row["prerequisite_to_revise"]))
