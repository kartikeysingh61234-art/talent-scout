# Demo walkthrough script (target: 2:30)

Screen-record with Loom or OBS. Keep the editor on the left, terminal on the right. Rehearse once.

| Time | Show | Say (in your own words) |
|---|---|---|
| 0:00 | README diagram | "This agent turns a hiring request into an evidence-backed market brief. LLM reads and writes; Python does all the counting." |
| 0:20 | `graph.py` | "One StateGraph. Two decisions are conditional edges: clear or ambiguous, and enough postings or broaden. Both are pure functions of state, no LLM." |
| 0:45 | `state.py` | "Typed state. The fields with `operator.add` reducers are what let parallel batch workers merge safely." |
| 1:00 | `nodes.py` → `clarify` | "`interrupt()` pauses; the MemorySaver checkpoint parks the run; `Command(resume=...)` on the same thread re-enters the node. Nothing with side effects sits before the interrupt because the node re-runs." |
| 1:30 | Terminal: `python -m scout.cli "Engineer, Texas"` | Answer the questions live. "It paused before any API call, then resumed with my answers." |
| 1:55 | `tools.py` + `fetch` | "The API is a `@tool`; the model chooses the calls. The model sees a summary, full postings travel as the tool artifact." |
| 2:10 | `brief.py` audit + a brief's `evidence` | "Counts and confidence are overwritten from computed stats, and any number in the prose that isn't in the evidence is replaced." |
| 2:25 | `samples/` + limitations in README | "Known limits: truncated descriptions, predicted salaries, no supply data." |

Tip: pre-run the clear example so the terminal part only needs the ambiguous run.
