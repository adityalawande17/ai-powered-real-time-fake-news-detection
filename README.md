# Fake News Verifier - core loop

Pipeline: preprocess -> claim extraction (OpenAI) -> live fact-check search (Google Fact Check Tools)
-> compare each reviewed claim and rating with the submitted claim (OpenAI) -> claim-level fact-check verdicts.
When fact-checks are inconclusive, a separate OpenAI web-search assessment and citations are displayed.

## Run
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` (or edit your existing file) and add your two API keys.
   - OpenAI key: https://platform.openai.com/api-keys
   - Fact Check key: enable "Fact Check Tools API" in Google Cloud Console, then create an API key.
   - Optional: set `OPENAI_MODEL` to an OpenAI model available to your account that supports the Responses API and web search. The default is `gpt-6-luna`.
   - `LOW_COST_MODE=true` by default: analyzes up to one claim and checks up to three sources. The interface switch selects low-cost or standard mode per check. `LOW_COST_MODE=false` changes the server default; restart after changing it. Clients can also send a `low_cost_mode` boolean in `POST /api/verify`.
3. `python -m pip install -r requirements.txt` (if dependencies are not already installed), then `python -m uvicorn main:app --reload`.
4. Open http://127.0.0.1:8000

## Verdicts
- Each claim can be supported or refuted using a matching reviewed claim with a clear rating or a cited web assessment. Ambiguous matches, conflicting reviews, and absent evidence may result in insufficient evidence.
- The overall result summarizes the claim-level outcomes; mixed or partly unverified outcomes are shown as mixed findings.
- Low-cost mode checks at most one extracted claim. An article-level summary therefore does not cover any other claims in the submitted text. Matching is model-assisted and can be wrong; inspect the linked reviewed claims and sources. Optional language scoring is disabled.
- For an inconclusive fact-check, the app assesses public HTML sources in batches of three, prioritizing different hostnames and checking at most three in low-cost mode (12 in standard mode), within a 75-second per-claim assessment budget. It stops after two relevant assessments or the limit; different hosts do not guarantee independent ownership, and unchecked sources might disagree. The reader validates DNS addresses, connects to a validated public IP over TLS, does not follow redirects, and bounds response size. It requires a quoted passage and a second model assessment. A web verdict requires the search and source assessments to agree. PDFs, blocked pages, and redirects are not assessed.
- The results show OpenAI request counts and token usage reported by successful responses. Missing/error responses may not report usage; search requests may trigger multiple billable actions. These numbers are not a dollar estimate, provider bill, or spending cap. Check the OpenAI usage dashboard for actual charges and configure account limits there.
- Independent claims can proceed concurrently, with a shared per-request limit on network work. Timeouts, rate limits, access failures, and malformed responses are shown separately when possible. Requests are not automatically retried, avoiding unexpected repeated API charges; try again manually when appropriate.
- Model and web-search availability, rate limits and charges depend on the account and model. Each inconclusive claim may trigger a separate search request; see https://developers.openai.com/api/docs/pricing. Submitted text is sent to OpenAI; extracted claims are also sent to Google's Fact Check Tools API.

## Not yet built
Adversarial check (Phase 5), linguistic/XGBoost layer (Phase 6), caching (Phase 9), multimodal.

## Evaluation
Run `python -m unittest discover -s tests` for mocked tests. See `evaluation/README.md` for a small manual checklist and its limitations; it is not an accuracy benchmark.
