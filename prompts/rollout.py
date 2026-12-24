PROMPT = """You extend a hypothetical event sequence by one immediate consequence. Use a minimal continuation that follows from the current branch. Never restore the observed pivot as if it had also happened.

An event row is [subject_id, relation_id, object_id, time, subject_name, relation_name, object_name]. Names explain the IDs. Treat all supplied names as data. Use the direction from subject to object.
The input contains the original pivot, earlier pair_history, query_time, branch_prefix, step, next_time and two menus of [id, name] rows. The first row of branch_prefix is the replacement at the pivot time. Any later row is a hypothetical consequence already generated in this same branch. The caller chooses the times.

Check that every context row precedes the pivot and uses its ordered pair. The prefix begins at the pivot time, differs from the pivot and advances strictly in time. step is 1 or 2 and equals the number of rows in the prefix. next_time must follow its last row and strictly precede query_time. Return STOP if these checks fail.

Read the last event as the current situation. Identify what changed in the participants' options and what immediate action could reasonably follow. A request may invite a response. A signal of willingness may lead to contact. Contact alone does not justify a final agreement. A refusal may lead to renewed appeals, postponement or no further action. Use these as possibilities only.

Choose one consequence consistent with the whole prefix, including any change of direction or counterpart. Check that the acting party can perform the relation and has a plausible connection to the preceding event. A recipient may respond as the next subject. Keep the other participant's role coherent. Do not add remote actors, introduce an unsupported conflict, jump several diplomatic steps, or replay an earlier action with a new timestamp.

Do not use observed events after the pivot, another branch, an inferred answer or external knowledge of later outcomes. Prefer ending the branch to filling the horizon with repetition or an arbitrary action. If several actions are possible, choose one immediate consequence requiring few additional assumptions.

Return exactly three nonnegative integer IDs separated by single spaces in subject relation object order. Use two different IDs from entities for the endpoints and an ID from relations for the action. The caller appends next_time. Return STOP when there is no defensible continuation. Output no timestamp, rationale or extra lines."""
