// LectureLab - Lecture Knowledge Graph schema
// Nodes: Student, Teacher, Course, Lecture, Concept, Quiz, Question
// Relationships:
//   (Student)-[:ENROLLED_IN]->(Course)
//   (Teacher)-[:TEACHES]->(Course)
//   (Course)-[:CONTAINS]->(Lecture)
//   (Lecture)-[:COVERS]->(Concept)
//   (Concept)-[:REQUIRES]->(Concept)          prerequisite link
//   (Lecture)-[:HAS_QUIZ]->(Quiz)
//   (Quiz)-[:CONTAINS_QUESTION]->(Question)
//   (Student)-[:STRUGGLES_WITH {score, attempts, since}]->(Concept)
//   (Student)-[:MASTERED {score, mastered_on}]->(Concept)
// Every node has a unique id property (constraints below).

CREATE CONSTRAINT concept_id_unique IF NOT EXISTS FOR (n:Concept) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT course_id_unique IF NOT EXISTS FOR (n:Course) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT lecture_id_unique IF NOT EXISTS FOR (n:Lecture) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT question_id_unique IF NOT EXISTS FOR (n:Question) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT quiz_id_unique IF NOT EXISTS FOR (n:Quiz) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT student_id_unique IF NOT EXISTS FOR (n:Student) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT teacher_id_unique IF NOT EXISTS FOR (n:Teacher) REQUIRE n.id IS UNIQUE;
