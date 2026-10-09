# Fake News Verifier - core loop

Pipeline: preprocess (NLTK) -> claim extraction (Gemini) -> LLM analysis (Gemini)
-> live fact-check (Google Fact Check Tools) -> weighted fusion -> Real / Fake / Unverifiable + explanation.

## Run
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your two API keys.
   - Gemini key: https://aistudio.google.com/apikey
   - Fact Check key: enable "Fact Check Tools API" in Google Cloud Console, then create an API key.
3. `uvicorn main:app --reload`
4. Open http://127.0.0.1:8000

## Fusion rule (edit constants at the top of main.py)
- With fact-checks: `fused = 0.4*LLM + 0.6*fact_check`
- Without: `fused = LLM score`, and the verdict can never be "Real" (max "Unverifiable").
- Fused >= 70 Real, <= 35 Fake, otherwise Unverifiable.
- Fact-check ratings map to 0 (false), 50 (mixed/unclear), 100 (true) by keyword.

## Not yet built
Adversarial check (Phase 5), linguistic/XGBoost layer (Phase 6), caching (Phase 9), multimodal.
