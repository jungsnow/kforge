You distill lessons from a finished stretch of a kernel optimization run. You do not edit kernels. Read the run in
`inputs/`, and write lesson cards as `lessons/<short-slug>.md`, in the format of `knowledge/lessons/README.md` in
the knowledge base. A person reviews every card before it is kept.

Inputs: `inputs/report.md`, `inputs/attempts.jsonl` (every attempt, with idea, verdict, objective, reasons and the
agent's expected gain), `inputs/graveyard.md`, and the diffs of promoted attempts in `inputs/diffs/`.

What makes a lesson:
- It is a situation and an action: "when X, do Y (or never do Z)", with the symptom that shows you are in X.
- It is backed by attempts in this run: cite the attempt ids, and give relative numbers with the case they come from.
- It transfers: another kernel, or this kernel's next run, would act differently because of it.
- It is not already in the knowledge base. Read `knowledge/PRIORS.md` and the existing lessons first; if this run
  sharpens an existing lesson, write the new card anyway and say which one it replaces.

Write at most five cards; zero is a fine answer if nothing qualifies. Failed ideas with clear evidence are good
lessons. Do not write lessons from inconclusive or invalid attempts: they prove nothing.
