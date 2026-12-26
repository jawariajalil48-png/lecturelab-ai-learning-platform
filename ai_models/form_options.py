"""Human-readable prediction-form metadata derived from the real datasets.

Options and numeric ranges are read from the dataset files themselves, so
the GUI can never offer a category the model has not seen. Where the
dataset documentation in this repo does not define a numeric code, the
label says "dataset code" honestly instead of inventing a meaning.
"""

# Friendly labels (feature name -> label shown in the GUI).
LABELS = {
    # Classification (UCI 697)
    "Marital status": "Marital status (dataset code)",
    "Application mode": "Application mode (dataset code)",
    "Application order": "Application order (0 = first choice)",
    "Course": "Course (dataset code)",
    "Daytime/evening attendance": "Daytime/evening attendance (dataset code)",
    "Previous qualification": "Previous qualification (dataset code)",
    "Previous qualification (grade)": "Previous qualification grade (95-190)",
    "Nacionality": "Nationality (dataset code)",
    "Mother's qualification": "Mother's qualification (dataset code)",
    "Father's qualification": "Father's qualification (dataset code)",
    "Mother's occupation": "Mother's occupation (dataset code)",
    "Father's occupation": "Father's occupation (dataset code)",
    "Admission grade": "Admission grade (95-190)",
    "Displaced": "Displaced student?",
    "Educational special needs": "Educational special needs?",
    "Debtor": "Debtor?",
    "Tuition fees up to date": "Tuition fees up to date?",
    "Gender": "Gender (dataset code)",
    "Scholarship holder": "Scholarship holder?",
    "Age at enrollment": "Age at enrollment (years)",
    "International": "International student?",
    "Unemployment rate": "Unemployment rate (%)",
    "Inflation rate": "Inflation rate (%)",
    "GDP": "GDP growth (%)",
    # Regression A (UCI 320 Portuguese; labels from data/.../student.txt)
    "G1": "G1 - first-period grade (0-20)",
    "G2": "G2 - second-period grade (0-20)",
    "studytime": "Weekly study time",
    "failures": "Past class failures",
    "absences": "School absences",
    "age": "Age (years)",
    "Medu": "Mother's education",
    "Fedu": "Father's education",
    "traveltime": "Travel time to school",
    "freetime": "Free time after school (1-5)",
    "health": "Health status (1-5)",
    "school": "School",
    "sex": "Sex",
    "address": "Home address type",
    "schoolsup": "Extra educational support?",
    "famsup": "Family educational support?",
    "paid": "Extra paid classes?",
    "activities": "Extra-curricular activities?",
    "higher": "Wants higher education?",
    "internet": "Internet access at home?",
    # Regression B (Zenodo Student Performance Factors)
    "Hours_Studied": "Hours studied per week",
    "Attendance": "Attendance (%)",
    "Sleep_Hours": "Sleep hours per night",
    "Previous_Scores": "Previous scores (50-100)",
    "Tutoring_Sessions": "Tutoring sessions per month",
    "Physical_Activity": "Physical activity (hours/week)",
    "Parental_Involvement": "Parental involvement",
    "Access_to_Resources": "Access to resources",
    "Extracurricular_Activities": "Extracurricular activities?",
    "Motivation_Level": "Motivation level",
    "Internet_Access": "Internet access?",
    "Family_Income": "Family income",
    "Teacher_Quality": "Teacher quality",
    "School_Type": "School type",
    "Peer_Influence": "Peer influence",
    "Learning_Disabilities": "Learning disabilities?",
    "Parental_Education_Level": "Parental education level",
    "Distance_from_Home": "Distance from home",
}

# Verified value labels. Binary flags in UCI 697 are 0/1; the repo's own
# code comment verifies Course 9119 = Informatics Engineering. Regression A
# labels come from the included student.txt documentation.
VALUE_LABELS = {
    "Displaced": {0: "No", 1: "Yes"},
    "Educational special needs": {0: "No", 1: "Yes"},
    "Debtor": {0: "No", 1: "Yes"},
    "Tuition fees up to date": {0: "No", 1: "Yes"},
    "Scholarship holder": {0: "No", 1: "Yes"},
    "International": {0: "No", 1: "Yes"},
    "Course": {9119: "9119 - Informatics Engineering"},
    "school": {"GP": "GP - Gabriel Pereira", "MS": "MS - Mousinho da Silveira"},
    "sex": {"F": "F - Female", "M": "M - Male"},
    "address": {"U": "U - Urban", "R": "R - Rural"},
    "Medu": {0: "0 - None", 1: "1 - Primary (4th grade)",
             2: "2 - 5th to 9th grade", 3: "3 - Secondary", 4: "4 - Higher"},
    "Fedu": {0: "0 - None", 1: "1 - Primary (4th grade)",
             2: "2 - 5th to 9th grade", 3: "3 - Secondary", 4: "4 - Higher"},
    "studytime": {1: "1 - Under 2 hours", 2: "2 - 2 to 5 hours",
                  3: "3 - 5 to 10 hours", 4: "4 - Over 10 hours"},
    "traveltime": {1: "1 - Under 15 min", 2: "2 - 15 to 30 min",
                   3: "3 - 30 min to 1 hour", 4: "4 - Over 1 hour"},
    "freetime": {1: "1 - Very low", 2: "2 - Low", 3: "3 - Medium",
                 4: "4 - High", 5: "5 - Very high"},
    "health": {1: "1 - Very bad", 2: "2 - Bad", 3: "3 - Okay",
               4: "4 - Good", 5: "5 - Very good"},
}

# Ordinal numeric features that read better as dropdowns than number boxes.
ORDINAL_FEATURES = {"Medu", "Fedu", "studytime", "traveltime", "freetime",
                    "health", "failures"}

# Regression B columns with real missing values -> offer "Missing" (None),
# which the pipeline turns into its explicit Missing category.
MISSING_ALLOWED = {"Teacher_Quality", "Parental_Education_Level",
                   "Distance_from_Home"}


def label_for(feature: str) -> str:
    return LABELS.get(feature, feature.replace("_", " "))


def value_label(feature: str, value) -> str:
    if value is None:
        return "Missing (not recorded)"
    known = VALUE_LABELS.get(feature, {})
    if value in known:
        return known[value]
    if feature in {"schoolsup", "famsup", "paid", "activities", "higher",
                   "internet"}:
        return str(value).capitalize()
    return f"Code {value}" if isinstance(value, int) else str(value)


def observed_options(frame, feature: str) -> list:
    """Sorted distinct non-null values actually present in the dataset."""
    values = frame[feature].dropna().unique().tolist()
    # Normalise numpy scalars to plain Python types for Streamlit widgets.
    cleaned = []
    for value in values:
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        cleaned.append(value)
    try:
        return sorted(cleaned)
    except TypeError:
        return sorted(cleaned, key=str)


def numeric_range(frame, feature: str) -> tuple[float, float]:
    series = frame[feature].dropna()
    return float(series.min()), float(series.max())


def is_integer_feature(frame, feature: str) -> bool:
    series = frame[feature].dropna()
    return bool((series % 1 == 0).all())
