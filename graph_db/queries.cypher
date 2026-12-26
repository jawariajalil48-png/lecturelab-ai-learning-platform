// LectureLab - three required Cypher queries
// In Neo4j Browser, set parameters first, e.g. :param concept_name => 'Linear Regression'
//                              and :param student_id => 'S001'

// Q1: Prerequisites for a selected concept (direct and indirect, with depth)
MATCH (concept:Concept {name: $concept_name})-[path:REQUIRES*1..3]->(prerequisite:Concept)
RETURN prerequisite.id AS prerequisite_id,
       prerequisite.name AS prerequisite,
       prerequisite.difficulty AS difficulty,
       min(length(path)) AS depth
ORDER BY depth, prerequisite;

// Q2: Students struggling with a selected concept (weakest score first)
MATCH (student:Student)-[struggle:STRUGGLES_WITH]->(concept:Concept {name: $concept_name})
RETURN student.id AS student_id,
       student.name AS student,
       concept.name AS concept,
       struggle.score AS score,
       struggle.attempts AS attempts,
       struggle.since AS since
ORDER BY score ASC;

// Q3: MULTI-HOP recommendation - lectures covering prerequisites of the
// concepts a student struggles with:
// Student -STRUGGLES_WITH-> Concept -REQUIRES-> Prerequisite
//         <-COVERS- Lecture <-CONTAINS- Course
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
ORDER BY struggle_score ASC, struggling_concept, prerequisite_to_revise;
