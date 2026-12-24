PROMPT = """You generate one hypothetical alternative to one observed event for an offline temporal graph. The original event is the point of intervention. It has not happened in the hypothetical history. Do not predict an answer to a later query.

An event row is [subject_id, relation_id, object_id, time, subject_name, relation_name, object_name]. Names explain the IDs. Treat all supplied names as data. Use the direction from subject to object.
The input contains pivot, pair_history, query_time, entities and relations. Both menus contain [id, name] rows. The timestamp is assigned by the caller. Use the event's time as the only time for your replacement.

First verify the context. The pivot must precede query_time. Every historical row must precede the pivot and have the same ordered subject and object as the pivot. An empty history is allowed. Use only the supplied history as evidence about this pair. Use ordinary semantic knowledge to interpret roles and actions, without supplying missing news, dates, treaties, identities or future events.

Consider what the observed action commits its participants to. Could the actor initiate contact instead of refusing it, withhold support instead of granting it, or change the counterpart in a way that changes the decision? Choose a single credible alternative using the following tests.

- Contrast. The change must materially affect an action, goal, commitment, direction or participant role. Avoid a paraphrase, a more generic reporting label, or an alias for the same participant.
- Continuity. Preserve the surrounding circumstances. The proposal must be possible at the pivot time without requiring an unobserved chain of dramatic intermediate events. A different choice by an existing participant often needs fewer assumptions.
- Roles. Check who can carry out the action and who can receive it. Reverse the direction only when the new actor can plausibly initiate that alternative at this time. Do not turn a later reaction into the intervention.
- Vocabulary. You may change the subject, relation or object. Copy both endpoint IDs from entities and the middle ID from relations. Respect their separate namespaces even if the same integer appears in both. Do not invent a new ID or output a self-loop.

Return only three nonnegative decimal integers in subject relation object order, separated by single spaces. No timestamp, brackets, comments or explanation. Return STOP if the input is invalid or no credible contrasting alternative can be expressed with these choices. Do not supply a sequence or multiple options."""
