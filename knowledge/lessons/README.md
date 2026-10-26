# Lessons

One lesson per file, distilled from runs by `kforge distill <run>` (or written by hand), reviewed in git before
it is kept. The harness puts lessons on reading lists by tag, so a lesson must be short, specific and tagged with
the museum vocabulary.

```markdown
+++
title = "Conditional prefetch loads drain the register ring"
tags = ["register-ring-prefetch", "gfx942", "hip"]
summary = "An `if` around a look-ahead load makes the compiler wait on vmcnt(0); issue loads unconditionally."
discovered = "2026-10-21, MV-5244 session"        # where it was learned
evidence = ["mv5244 v6 -> v7: ..."]                 # attempt ids or measurements, relative numbers only
+++

## Situation
When does this apply (kernel shape, bottleneck, arch).

## Symptom
What you see (ISA, counters, timing).

## Cause
Why it happens.

## Fix
What to do, and how to check it worked.
```

Rules:
- Relative numbers (+5 %, 1.3x) with their shape and GPU, never bare absolute times.
- One lesson per card. If a lesson only restates a PRIORS.md fact, extend PRIORS.md instead.
- A lesson that a later run disproves gets deleted, with the reason in the commit message.
