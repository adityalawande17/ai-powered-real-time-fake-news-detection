# Fake News Verifier - core loop

Pipeline: preprocess -> claim extraction (Gemini) -> live fact-check search (Google Fact Check Tools)
-> compare each reviewed claim and rating with the submitted claim (Gemini) -> claim-level fact-check verdicts.
When fact-checks are inconclusive, a separate Gemini Google Search grounded assessment and citations are displayed.

## Run
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your two API keys.
   - Gemini key: https://aistudio.google.com/apikey
   - Fact Check key: enable "Fact Check Tools API" in Google Cloud Console, then create an API key.
3. `python -m pip install -r requirements.txt` (if dependencies are not already installed), then `python -m uvicorn main:app --reload`.
4. Open http://127.0.0.1:8000

## Verdicts
- Each claim is supported or refuted only when the model finds a matching reviewed claim with a clear rating. Ambiguous matches, conflicting reviews, and absent evidence result in insufficient evidence.
- The overall result summarizes the claim-level outcomes; mixed or partly unverified outcomes are shown as mixed findings.
- Language scores are separate AI observations and do not determine the verdict. Matching is model-assisted and can be wrong; inspect the linked reviewed claims and sources.
- For an inconclusive claim, the web assessment is generated directly by Gemini with Google Search grounding. It is displayed separately and does not change the overall fact-check verdict. A citation links to a source for part of the assessment, not necessarily the entire claim. Assessments can be wrong; check sources. If grounding metadata or required search suggestions are missing, the assessment is not displayed.
- Grounding availability, rate limits and charges depend on the configured model and account. Each inconclusive claim may trigger a separate search request; see https://ai.google.dev/gemini-api/docs/pricing. Submitted claims are sent to Google.

## Not yet built
Adversarial check (Phase 5), linguistic/XGBoost layer (Phase 6), caching (Phase 9), multimodal.
