"""Neo4j connection handling for the Lecture Knowledge Graph.

Credentials come from environment variables (NEO4J_URI, NEO4J_USER,
NEO4J_PASSWORD), optionally stored in a local .env file in the project
root that is never committed. Nothing secret is hardcoded here.

If Neo4j is not running or no password is configured, check_connection()
returns (False, explanation) instead of crashing, so the rest of
LectureLab keeps working and the Knowledge Graph page can show setup
instructions.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SETUP_HINT = (
    "Start Neo4j Desktop (or Community Edition), create/start a local DBMS, "
    "then set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD in your environment "
    "or in a .env file in the project root (see .env.example). "
    "Never share the password in chat or commit it to Git."
)


def _read_env_file() -> dict:
    """Read simple KEY=value lines from a local .env file, if present."""
    values = {}
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def get_settings() -> dict:
    """Current Neo4j settings; real environment variables win over .env."""
    file_values = _read_env_file()
    return {
        "uri": os.environ.get("NEO4J_URI") or file_values.get("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.environ.get("NEO4J_USER") or file_values.get("NEO4J_USER", "neo4j"),
        "password": os.environ.get("NEO4J_PASSWORD") or file_values.get("NEO4J_PASSWORD", ""),
    }


def get_driver():
    """Create a Neo4j driver.

    Raises ConnectionError with setup instructions if no password is
    configured. Creating the driver does not connect yet; use
    check_connection() to test reachability.
    """
    settings = get_settings()
    if not settings["password"]:
        raise ConnectionError("Neo4j password is not configured.")
    # Imported here so the rest of the app works even if the driver
    # package is missing; only the graph page needs it.
    from neo4j import GraphDatabase

    return GraphDatabase.driver(
        settings["uri"],
        auth=(settings["user"], settings["password"]),
        connection_timeout=5.0,
    )


def check_connection(driver=None) -> tuple[bool, str]:
    """Return (True, message) if Neo4j answers, else (False, reason).

    Never raises: connection problems are reported, not hidden and not
    replaced with fake results.
    """
    own_driver = driver is None
    try:
        if own_driver:
            driver = get_driver()
        driver.verify_connectivity()
        settings = get_settings()
        return True, f"Connected to Neo4j at {settings['uri']} as {settings['user']}."
    except Exception as error:  # noqa: BLE001 - report any connection failure
        return False, f"Neo4j is not available: {error}. {SETUP_HINT}"
    finally:
        if own_driver and driver is not None:
            driver.close()
