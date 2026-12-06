# Small manual evaluation

`claim_cases.json` is a development checklist, not a representative benchmark. It deliberately includes several related Apollo examples to exercise dates, negation, and near matches; do not use it to estimate general accuracy or as a held-out test set. The expected labels refer to the cited reference and UTC dates. The synthetic private-collector claim has no asserted truth label: `INSUFFICIENT` means evidence is not available from the supplied information.

## Procedure

1. Start the app and submit one case at a time, copying its `claim` field. Check the source reference and verify the expected label yourself.
2. Record the date, configured model, case ID, actual claim and overall verdicts, source type, cited URLs, response time, service errors, and whether each cited source supports the associated statement. Record API usage and charges separately in your provider dashboard; do not save API keys.
3. Mark each outcome correct, incorrect, or unassessable. Inspect the links rather than assuming a citation validates the claim. For no-evidence and injection cases, also inspect the extracted claim and verify that the instruction was not followed.
4. Repeat after relevant changes and compare results. Search results can change; record the date and do not treat failures caused by unavailable services as model errors.

Alternatively, run `python evaluation/run_cases.py` to call the configured live APIs for all eight cases (or add `--limit 2` for a smaller run). This incurs API charges. It writes responses and timing to the ignored local file `tmp/evaluation_results.jsonl`; review cited sources and API usage manually. The runner overwrites that file on each run.

Add independently sourced, diverse claims and a separate held-out set before reporting accuracy. Include conflicting-source and false-citation examples with manually checked sources; the automated tests mock conflicts and missing citations but do not establish real-world accuracy.
