# Held-out v1: baseline and relevance-fix check

Dataset: `held_out_v1.json`, 12 hand-selected cases, SHA-256 `aba588313f5ad64eaf54ddbec4fb74a18ca8931feb814be89b33c94f5df4876a`. The set contains 5 supported claims, 5 refuted claims, and 2 synthetic insufficient-evidence cases. It was assembled on 6 December 2026 using the linked reference sources, after the earlier development checklists. Cases are related pairs, cover a few subject areas, and are not a representative sample.

## Baseline run

The pre-fix live run used `gpt-6-luna`. All 12 overall verdicts matched the expected labels (5 supported, 5 refuted, 2 insufficient). The mean response time was 25.03 seconds; the range was 10.28–56.60 seconds. The local raw records are in an ignored `tmp/` file. API charges were not available in the run records; inspect the provider usage dashboard for cost.

The match count does **not** establish accuracy: this is a tiny, curated set with paired claims, synthetic cases, and no representative sampling. A matching verdict does not prove that the explanation or individual citations support it. The two insufficient-evidence labels are operational expectations, not factual labels about whether the hypothetical events occurred.

## Evidence audit: failures hidden by correct verdicts

- For the synthetic unsigned-letter claim, two completely different documents were marked as contradicting the claim. They describe other people or events and cannot disprove the unknown event. The overall verdict happened to be insufficient because the separate web summary was inconclusive.
- For the incorrect Nobel Physics claim, two passages said the author won the Literature prize. Those passages by themselves do not logically establish who won the Physics prize, even though the overall refuted verdict matches the official Nobel Foundation record.
- Some quoted passages omitted important context, such as the year or the entity to which a pronoun referred. Multiple sources also came from the same organization, so they should not automatically count as independent confirmation.
- Across source records, the run reported 41 readable, 10 unavailable, 15 blocked, 15 unsupported, and 76 not checked. These are source entries, not unique websites or a population-level access rate; repeated links may appear.

## Fix under test

The implementation now performs a second model assessment using only the exact quoted passage and the claim, without the first assessment or the rest of the page. It requires the second assessment to agree and otherwise marks the passage unclear. This is a guard against unrelated or context-dependent quotations, not a proof of entailment: the same model can still make errors. It adds model requests, latency, and cost. Two mocked tests cover an unrelated quotation and a failure of the second assessment.

## Repeat after fix

The repeat again matched all 12 expected overall verdicts. Its mean response time was 33.96 seconds (range 13.56–73.20 seconds), compared with 25.03 seconds for the baseline. This is an observed single-run comparison, not a controlled latency benchmark; search results and available sources differed between runs. The implementation also made additional model calls, but actual charges and per-call token usage were not recorded.

In the repeat, neither synthetic insufficient-evidence case had a source classified as supporting or contradicting it. For the Physics-prize claim, the displayed contradictory passage named the actual Physics laureates rather than merely stating that the author won Literature. This does not prove the new check eliminated the original error: the searches were nondeterministic and did not necessarily return the same passages. A mocked regression test does present an unrelated passage to the two-stage assessor and checks that a second `UNCLEAR` response prevents a contradiction label.

Remaining issues observed include quoted passages that rely on context outside the quotation (for example, a passage referring only to "the telescope") and replacement characters in some extracted source text. A model can agree with itself and still misjudge relevance, and multiple sources can have the same owner. Not all candidate sources or citations were individually reviewed.

Since the fix was motivated by this set, the repeat is a **regression check**, not an independent held-out evaluation. A new dataset is required before estimating generalization.
