# Live Demonstration Guide — LectureLab (~10 minutes)

## Before sir arrives
1. Open the inner LectureLab folder (containing `app.py`) in VS Code.
   Double-click `run.bat`, or activate `.venv` and run
   `streamlit run app.py`. Confirm the Dashboard opens at
   http://localhost:8501 (press Enter blank if Streamlit asks for email).
2. Start Neo4j Desktop, start your DBMS, confirm `.env` has your password.
   In the app: Knowledge Graph → Check connection → Initialise graph.
3. Have `docs/REQUIREMENT_CHECKLIST.md` open as your safety net.

## Script
**0. Dashboard (30s)** — "LectureLab turns learning material into a complete
learning experience, and demonstrates all five CSC262 requirements in six
sections." Point at the marks badges, metric cards and journey flow.

**1. Lecture Generator + journey (1.5 min)** — Topic "Linear Regression",
Intermediate difficulty, generate; flip Notes → Slides → Quiz. Submit the
quiz, then show Learning DNA: your profile and recommendation were built
from that score. Mention template-vs-source labelling honestly; upload a
small PDF if time allows.

**2. Classification, 10 marks (2 min)** — AI Prediction → Classification
tab. Inputs/target box, enrolment-time features, excluded semester columns
(leakage), metrics table, confusion matrix, feature importance. Mention
the baseline honestly. Click a preset, predict live, explain the
probability chart.

**3. Regressions, 15 marks (2 min)** — Regression A tab: MAE 0.748,
R² 0.857, actual-vs-predicted; change G2 and predict. Regression B tab:
MAE 0.450, R² 0.770; documented 101 and missing counts. Comparison tab:
different-scales warning.

**4. Agent, 10 marks (2 min)** — Scenario A struggling: answer wrongly
twice, agent revises; show state table + decision-history trace. Scenario
B high-performing: answer correctly, agent advances concept. Optional:
Personalised scenario starting from your quiz profile.

**5. Neo4j, 10 marks (1.5 min)** — Schema tables, connection status,
initialise, run Q1 prerequisites, Q2 struggling students, Q3 multi-hop
lecture recommendation. Explain the traversal in one sentence.

**6. Learning DNA, 5 marks (1 min)** — Your profile, Student A (weak) vs
Student B (strong), then before/after recommendations changing.

**Close (15s)** — "All metrics are computed live from the real datasets,
no result is hardcoded, and the code is modular Python running locally
in a desktop IDE."

## If something fails
- Neo4j won't connect: show the offline schema/prerequisite preview,
  setup steps and `.cypher` files; explain the password lives in `.env`,
  never in code. Do not claim live results you did not run.
- A prediction looks odd: explain probabilities/estimates and the known
  limitations (Enrolled class, G3 = 0 rows) — honesty earns marks.
- App won't start: check you opened the inner folder with `app.py`,
  Python is 3.12 (`py -3.12 --version`), and `.venv` is activated.
