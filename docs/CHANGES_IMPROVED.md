# LectureLab — Improved Version Changes

This version improves the GUI and rubric demonstration without changing the
datasets, model definitions, metrics, agent rules, graph data or Cypher
queries. Metrics remain computed live from the included datasets (seed 42).

## GUI

- Added `.streamlit/config.toml` light academic theme (navy/teal/gold) and
  shared CSS in `pages/ui.py`: hero banner, marks badges, cards, metric
  tiles, styled sidebar navigation with section icons, footer.
- Dashboard: hero, headline metric cards, clickable section cards,
  50-mark requirement table, and a "Your learning journey" panel.
- Consistent section headers, tabs on AI Prediction, wider tables,
  probability bar chart, feature-importance chart, polished
  actual-vs-predicted and confusion-matrix charts.

## Connected learning journey (session state)

- Lecture Generator quiz score now builds a session learning profile
  (`agent/journey.py`).
- Learning DNA shows your real profile and recommendations first.
- Learning Agent gains a Personalised scenario starting from your profile
  mastery; agent answers update the profile.
- Knowledge Graph recommends your weakest concept and previews its
  prerequisite path. Profile persists locally in data/journey_profile.json (resettable).

## Prediction forms

- Categorical/code features are dropdowns using values observed in the
  datasets; verified labels are shown (e.g. Course 9119 = Informatics
  Engineering, GP/MS schools, education/study-time levels), unknown codes
  are honestly labelled "dataset code".
- Numeric inputs are bounded to dataset ranges; Regression B missing
  categories can be selected explicitly.
- Illustrative presets (Example / Needs-support / Strong) for fast viva
  demos; Random Forest impurity feature importance aggregated per feature.

## Agent and graph visibility

- Agent: scenario comparison table, state table, mastery chart,
  decision-history line chart/table and decision-reason trace.
- Knowledge Graph: offline schema tables (labels, counts, properties),
  prerequisite-chain and lecture preview from setup data (labelled
  offline), step-by-step Neo4j setup, student names in the picker.
  Live results still come only from a connected Neo4j.

## Lecture Generator

- Difficulty selector (Beginner/Intermediate/Advanced) changes objectives
  wording, quiz length (3/5/8), guided-recall vs challenge exercises.
- Upload source metadata (PDF pages/headings, PPTX slides/titles) shown;
  template/source honesty labelling unchanged.

## Run / submission safety

- `requirements.txt` pinned to versions verified on Python 3.12.
- Added `run.bat` (double-click on Windows) and `run.ps1`.
- README rewritten with exact VS Code steps, execution-policy command,
  nested-folder warning, Neo4j steps and requirement mapping.
- Added `docs/REQUIREMENT_CHECKLIST.md`; updated demonstration and
  screenshot guides. Test count in docs matches the actual suite run
  recorded in `docs/FINAL_COMPLETION_REPORT.md`.
