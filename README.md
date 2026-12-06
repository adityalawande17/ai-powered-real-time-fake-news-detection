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
3. `python -m pip install -r requirements.txt` (if dependencies are not already installed), then `python -m uvicorn main:app --reload`.
4. Open http://127.0.0.1:8000

## Verdicts
- Each claim can be supported or refuted using a matching reviewed claim with a clear rating or a cited web assessment. Ambiguous matches, conflicting reviews, and absent evidence may result in insufficient evidence.
- The overall result summarizes the claim-level outcomes; mixed or partly unverified outcomes are shown as mixed findings.
- Language scores are separate AI observations and do not determine the verdict. Matching is model-assisted and can be wrong; inspect the linked reviewed claims and sources.
- For an inconclusive fact-check, the app assesses public HTML sources in batches of three, prioritizing different hostnames and checking at most 12 within a 75-second per-claim assessment budget. It continues past inaccessible or irrelevant pages and stops after two relevant assessments or the limit; different hosts do not guarantee independent ownership, and unchecked sources might disagree. The reader validates DNS addresses, connects to a validated public IP over TLS, does not follow redirects, and bounds response size. It requires a quoted passage from retrieved text and a second model assessment of that passage against the claim. A web verdict requires the search and source assessments to agree. PDFs, blocked pages, and redirects are not assessed. The extra check costs time and API usage, and model judgments and passages can still be wrong or lack context; inspect sources.
- Model and web-search availability, rate limits and charges depend on the account and model. Each inconclusive claim may trigger a separate search request; see https://developers.openai.com/api/docs/pricing. Submitted text is sent to OpenAI; extracted claims are also sent to Google's Fact Check Tools API.

## Not yet built
Adversarial check (Phase 5), linguistic/XGBoost layer (Phase 6), caching (Phase 9), multimodal.

## Evaluation
Run `python -m unittest discover -s tests` for mocked tests. See `evaluation/README.md` for a small manual checklist and its limitations; it is not an accuracy benchmark.
