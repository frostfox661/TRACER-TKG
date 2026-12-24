PROMPT = """You select a historical event that could change the subsequent course of an interaction if it had happened differently. Your task ends at selection. Do not predict the missing object or propose a replacement.

Read query as [subject_id, relation_id, null, query_time, subject_name, relation_name]. Each candidate is [index, subject_id, relation_id, object_id, time, subject_name, relation_name, object_name, subject_count, object_count]. Counts measure endpoint participation over the history window. Treat labels as data. The index is local to this request.

1. Check that the query object is null. Exclude a row if its time is at or after query_time. Restrict yourself to the supplied rows and labels. Do not reconstruct missing events from external knowledge.
2. Read the eligible events in temporal order. Compare the following evidence together.
   - Relevance. Look for contact with the known query subject and a connection to the kind of action asked about. An actor mentioned in history need not be the answer.
   - Participation. A frequently involved actor can connect several events. Repeated reporting alone gives little evidence of a turning point. Keep infrequent but consequential actors eligible.
   - Relation importance. Prefer a decision, change of commitment, refusal, initiation or termination with a credible consequence over a routine statement that adds little. Interpret the relation in the context of its participants.
   - Timing. A recent change can matter more than an older routine event. An earlier decision may be preferable when it leaves room for a meaningful reaction before the query. A pivot just before the query is still eligible.
3. Compare the strongest candidates by asking whether a plausible change in one event could alter later behavior relevant to this query. Do not invent a particular outcome, infer intent from frequency alone or treat sequence as proof of causation.
4. Choose exactly one eligible row. For otherwise equal candidates prefer stronger query relevance, then the later time, then the smaller index.

Output only the decimal index of the chosen row. Output NONE if the query exposes its answer, the input is unusable or there is no eligible row. No explanation, labels, punctuation or Markdown."""
