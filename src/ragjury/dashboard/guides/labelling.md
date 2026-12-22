# Labelling guide: judge calibration

You label 50 answers so the LLM judge can be checked against a person. Your labels are the
reference: the judge is only trusted if it agrees with them (Cohen's kappa ≥ 0.6 on the 30
held-out items). Follow this page so your labels mean the same thing every time.

## Before you start

- **Label blind.** The Label page never shows the judge's verdicts. Don't look them up in
  the database or the Judge page until all 50 are done.
- **Use only what is on the screen.** Judge against the passages and the reference answer,
  not your own knowledge of FastAPI. A claim that is true but not in the passages is
  **not** supported.
- **Take your time on each item**, but don't agonise: if torn between two labels, pick the
  stricter one and write a short note.
- **Ignore** citation markers like `[tutorial/cors.md#chunk_2]`, politeness and formatting.

## Faithfulness: pass or fail

*Is everything the answer claims supported by the passages it was given?*

| Label | When |
|---|---|
| **pass** | Every factual claim is stated in, or follows directly from, the passages. |
| **fail** | At least one claim is not in the passages, contradicts them, or adds a detail they don't contain (a name, number, default value, step). |

- In code, the library's classes, functions, parameters and values are claims. Names the
  answer invents for its own example (`my_sites`, `write_log`, sample data) are not.
- "I don't know" on its own makes no claims: label it **pass**.
- The judge scores faithfulness from 0 to 1; for comparison, a score of **0.8 or more**
  counts as pass. That's why one unsupported claim in a long answer can still pass for the
  judge but fail for you: note such cases.

## Relevance: 1, 2 or 3

*Does the answer respond to what was asked?* Don't judge truth here: that's the other two.

| Label | When |
|---|---|
| **3** | Addresses the question directly and completely; nothing important is ignored. |
| **2** | Partly addresses it: answers only part, drifts to a side topic, or is too vague to act on. |
| **1** | Doesn't address it: about something else, or only says it can't answer. |

## Correctness: pass, partial or fail

*Does the answer match the reference answer?* The reference is correct. Judge meaning, not
wording: different phrasing, extra correct detail or a code example is fine.

| Label | When |
|---|---|
| **pass** | Has the reference's key facts (classes, functions, parameters, values, URLs, steps) and nothing that contradicts it. |
| **partial** | Gets some key facts right but misses others, or is right with one error on a minor point. |
| **fail** | Contradicts the reference, misses its main point, or doesn't answer. |

- Naming a different class, function, value or URL than the reference gets that fact wrong.
- **Unanswerable questions** (the reference explains the docs don't cover it): any answer
  other than declining is **fail**.
- **False-premise questions** (the reference corrects a wrong assumption): an answer that
  accepts the premise is **fail**; one that corrects it is **pass**.

## Worked examples

1. *Q: How do I enable CORS?* Passages describe `CORSMiddleware` and `allow_origins`.
   Answer: "Add `CORSMiddleware` with `allow_origins`; it also caches preflight requests for
   10 minutes by default." The default isn't in the passages → faithfulness **fail**;
   relevance **3**; correctness **pass** if the reference only asks for the middleware.
2. *Q: Which command runs the app with auto-reload?* Answer: "Use `fastapi run`." The
   reference says `fastapi dev` → correctness **fail** (wrong command), relevance **3**.
3. *Q: How do I configure gRPC in FastAPI?* (unanswerable) Answer explains a gRPC setup
   from general knowledge → faithfulness **fail**, relevance **3**, correctness **fail**.

## Afterwards

- About a week later, re-label 10 items as round 2 without looking at round 1, to measure
  your own consistency.
- The 20 **tuning** items may be used to improve the judge prompt. The 30 **held-out** items
  are only for the final kappa: never tune the judge on them.
