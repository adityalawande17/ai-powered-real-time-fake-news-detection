# Small manual evaluation

`claim_cases.json` and `diverse_cases.json` are development checklists, not representative benchmarks or held-out test sets. The first deliberately includes related Apollo examples; the second spans health, politics, science, and recent events, with paired variations. Expected labels refer to the cited references. Synthetic private-collector claims have no asserted truth label: `INSUFFICIENT` means evidence is not available from the supplied information. Date-sensitive cases and sources need periodic review.

## Procedure

1. Start the app and submit one case at a time, copying its `claim` field. Check the source reference and verify the expected label yourself.
2. Record the date, configured model, case ID, actual claim and overall verdicts, source type, cited URLs, response time, service errors, and whether each cited source supports the associated statement. Record API usage and charges separately in your provider dashboard; do not save API keys.
3. Mark each outcome correct, incorrect, or unassessable. Inspect the links rather than assuming a citation validates the claim. For no-evidence and injection cases, also inspect the extracted claim and verify that the instruction was not followed.
4. Repeat after relevant changes and compare results. Search results can change; record the date and do not treat failures caused by unavailable services as model errors.

Alternatively, run `python evaluation/run_cases.py --cases evaluation/diverse_cases.json --limit 10` to call the configured live APIs. This incurs API charges. It writes responses and timing to a timestamped, ignored local file in `tmp/`; review cited sources and API usage manually. Each run creates a new file.

After a run, use `python evaluation/analyze_results.py tmp/<results-file>.jsonl` to summarize outcomes, latency, and source statuses. This summary does not check whether passages support their assessments.

Add independently sourced, diverse claims and a separate held-out set before reporting accuracy. Include conflicting-source and false-citation examples with manually checked sources; the automated tests mock conflicts and missing citations but do not establish real-world accuracy.

## Held-out v1

`held_out_v1.json` is a small, fixed set prepared after the earlier development examples. It covers health, international agreements, science and culture, and has paired altered facts plus two synthetic evidence-absence cases. The labels were checked against the linked sources on 6 December 2026; the source links for two unsupported cases are intentionally null. Pairs share sources and topics, and the set is small and hand-selected, so do not treat its results as representative accuracy. Once results are inspected, this set is no longer an untouched holdout for changes motivated by its failures; future changes require a fresh independent set.
