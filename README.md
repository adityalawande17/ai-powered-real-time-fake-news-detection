# Claim Check

Claim Check is a final-year project that helps users examine factual claims in news articles, social media posts, or other text. It looks for published fact-checks and, when needed, searches for web evidence. It then shows the result, the reasons behind it, and the available source links.

The aim is to make it easier to **pause, inspect the evidence, and make an informed decision**. The application is an aid to research, not a guaranteed way to determine the truth. AI can misunderstand claims or sources, and some evidence may be unavailable or outdated.

## Current features

- **Text-based claim checking:** Paste a claim, post, or article containing between 10 and 5,000 characters.
- **Claim extraction:** OpenAI identifies factual statements that can be checked. Longer texts may contain more claims than the selected mode checks.
- **Published fact-check search:** Google Fact Check Tools searches for existing reviews. The application compares each reviewed claim with the submitted claim before using its rating.
- **Web evidence when necessary:** If published fact-checks are inconclusive, the application can search the web, read accessible source pages, and assess relevant passages. The web search summary is preliminary; its citations alone are not proof.
- **Claim-level results and evidence:** Results show the claim, verdict, explanation, available sources and passages, and review or publication dates when available.
- **Progress updates:** The interface shows stages such as searching fact-checks, searching the web, and assessing sources.
- **Low-cost mode switch:** Choose between checking fewer claims and sources or performing a broader check. The interface also reports available OpenAI request and token counts.
- **Dark home page:** Navigation explains the project, and a button opens the claim input at the bottom of the page. The left sidebar contains the mode switch and a placeholder for future history.

## How a check works

1. Enter text and choose a mode.
2. OpenAI extracts a limited number of checkable claims.
3. The app searches Google Fact Check Tools for reviews of each claim and uses OpenAI to judge whether a review matches it.
4. If the fact-checks do not resolve a claim, the app can search the web and try to read candidate sources. It asks the model to identify a relevant quotation and then checks that quotation in a second assessment.
5. The app combines the available evidence into a claim-level verdict and an overall summary. It displays the sources and any uncertainty or service errors.

An accessible source passage and the web assessment must agree before a web assessment can produce a supported or refuted verdict. The second assessment is another AI check, not independent proof. Some links cannot be read, including blocked pages, redirects, and PDFs, so their content cannot be assessed by the current source reader. A matching published fact-check may provide a verdict without the web fallback.

## Understanding the results

| Result | Meaning |
| --- | --- |
| **Supported** | The available matching fact-checks or checked web evidence support the claim. |
| **Refuted** | The available matching fact-checks or checked web evidence contradict the claim. |
| **Insufficient evidence** | The available evidence did not resolve the claim. This does **not** mean the claim is false. |
| **Mixed findings** | The checked claims have different outcomes, or some remain unverified while others are resolved. |

The overall result summarizes only the claims the application actually checked. It is not a verdict on every sentence of an article. Source dates are included only when available and are not independently verified. Always open the links and check that the evidence really addresses the claim and its context.

## Low-cost and standard modes

| Mode | Maximum claims per submission | Maximum source pages assessed per claim |
| --- | ---: | ---: |
| Low-cost | 1 | 3 |
| Standard | 5 | 12 |

The switch applies to the next check. Low-cost mode may leave other statements in a longer article unchecked; standard mode can take longer and use more API credits. The application may stop checking sources earlier when it has enough relevant assessments or reaches its time limit.

The displayed request and token counts are **not a price estimate, a bill, or a spending cap**. Some failed responses may not report usage, and web search can have separate charges. Check the [OpenAI usage dashboard](https://platform.openai.com/usage) and your provider's current pricing and account limits for actual costs. Live verification and evaluation runs can incur charges.

## Technology used

- **Frontend:** HTML, CSS, and JavaScript.
- **Backend:** Python and FastAPI, served with Uvicorn.
- **AI and web search:** OpenAI Responses API and web search.
- **Published reviews:** Google Fact Check Tools API.
- **HTTP requests and configuration:** HTTPX and python-dotenv.
- **Tests:** Python `unittest` and a Node.js frontend test.

There is currently no database, account system, or persistent history.

## Set up and run locally

These instructions use PowerShell on Windows. You need Python 3.10 or newer, internet access, an OpenAI API key, and a Google Fact Check Tools API key. Node.js is optional and is only needed for the frontend test below. API access, supported models, and charges depend on your provider accounts.

1. Open PowerShell in the project folder and create a virtual environment in the ignored `tmp` folder:

   ```powershell
   python -m venv tmp\venv
   .\tmp\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   Using the environment's Python directly means you do not need to activate it. On macOS or Linux, use `tmp/venv/bin/python` instead.

2. Copy the example configuration, if you do not already have a `.env` file:

   ```powershell
   Copy-Item .env.example .env
   ```

   Open `.env` and fill in your keys:

   ```dotenv
   OPENAI_API_KEY=your_openai_key_here
   FACTCHECK_API_KEY=your_google_fact_check_key_here
   OPENAI_MODEL=gpt-6-luna
   LOW_COST_MODE=true
   ```

   Create an [OpenAI API key](https://platform.openai.com/api-keys). For the Google key, enable the Fact Check Tools API in your Google Cloud project and create an API key. Choose an `OPENAI_MODEL` available to your account that supports the Responses API and web search. The shown model is the project's configured default; availability and pricing can change. `LOW_COST_MODE` sets the initial switch position; the switch can change it for an individual check. Restart the server after changing `.env`.

   Keep `.env` private. It is ignored by Git; do not put your real keys in the README, source files, screenshots, or commits. If your key is exposed, rotate it with the provider.

3. Start the server:

   ```powershell
   .\tmp\venv\Scripts\python.exe -m uvicorn main:app --reload
   ```

4. Open <http://127.0.0.1:8000>. Select **Check a claim**, paste text, choose a mode in the sidebar, and submit it with the arrow button. The input also supports Ctrl+Enter (or Command+Enter on macOS).

Stop the server with Ctrl+C in PowerShell. If `uvicorn` is not recognized, use the `python -m uvicorn` command above rather than calling `uvicorn` directly. If dependencies are missing, repeat the installation step with the same Python executable used to start the server.

## Project structure

```text
final-year-project/
├── main.py                         # FastAPI routes and claim verification workflow
├── source_reader.py                # Fetches and extracts text from supported public web pages
├── requirements.txt                # Python dependencies
├── .env.example                    # Configuration template; no real keys
├── .gitignore                      # Excludes secrets, temporary files, and the local plan
├── static/
│   ├── index.html                  # Home page, verification interface, and browser logic
│   └── styles.css                  # Dark theme and responsive layouts
├── tests/
│   ├── test_display.cjs            # Frontend interaction and rendering tests
│   ├── test_frontend.py            # Homepage and stylesheet serving test
│   ├── test_progress.py            # Streaming progress tests
│   ├── test_source_reader.py       # Source reader tests
│   └── test_web_evidence.py        # Evidence and verdict tests
└── evaluation/
    ├── README.md                   # Evaluation procedure and limitations
    ├── claim_cases.json            # Initial development cases
    ├── diverse_cases.json          # Additional development cases
    ├── held_out_v1.json            # Previously held-out small case set
    ├── HELD_OUT_V1_RESULTS.md      # Results and evidence audit for that set
    ├── RUN_2026-12-06.md           # Earlier evaluation notes
    ├── run_cases.py                # Runs cases against live APIs
    └── analyze_results.py          # Summarizes saved run results
```

`.env`, `tmp/`, and the local `PROJECT_IMPLEMENTATION_PLAN.md` are ignored by Git. The plan is local planning material and is not part of the shared repository.

## Run tests

The Python tests use mocked services and do not require paid API calls:

```powershell
.\tmp\venv\Scripts\python.exe -m unittest discover -s tests
node tests/test_display.cjs
```

The second command requires Node.js. Tests check application behavior; passing them does not prove that real-world verdicts or sources are always correct.

## Evaluation

The `evaluation` folder contains small sets of example claims, scripts, and recorded findings. The first held-out set was used to guide a source-relevance fix, so it is no longer an independent test of later changes. It is small and hand-selected; its results should not be presented as general accuracy. The evidence audit also found that a correct verdict can still be accompanied by a misleading or insufficient passage.

To run cases against live services, first configure both API keys and then run, for example:

```powershell
.\tmp\venv\Scripts\python.exe evaluation\run_cases.py --cases evaluation\diverse_cases.json --limit 10
```

**This sends claims to external APIs and can incur charges.** It saves responses and timings to a new ignored file in `tmp/`. Use `evaluation/analyze_results.py` on that file and manually inspect the evidence and provider billing. See [evaluation/README.md](evaluation/README.md) for the full procedure and limitations.

## API endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Serves the home page. |
| `GET /api/config` | Returns the default low-cost setting. |
| `POST /api/verify` | Returns a complete verification result as JSON. |
| `POST /api/verify/stream` | Streams progress events and a final result as newline-delimited JSON; used by the interface. |

Both verification endpoints accept JSON such as `{"text":"A factual claim to check.","low_cost_mode":true}`. The mode is optional; when omitted, the server default is used. Interactive API documentation is available at `http://127.0.0.1:8000/docs` while the server is running.

## Known limitations and privacy

- The system relies on third-party services, available sources, and AI judgments. It can miss context, misunderstand evidence, or return an incorrect result. Sources with different websites are not necessarily independently owned.
- Source access failures, rate limits, timeouts, and conflicting or absent evidence can lead to an inconclusive result. Checks are not automatically retried; a request that reached a provider may still incur charges even if the connection fails.
- The current workflow is designed for English text. It does not verify images, video, or audio, and it does not detect deepfakes.
- The history panel is a visual placeholder. Checks are not saved for later, and there is no login or user profile.
- Submitted text is sent to OpenAI. Extracted claims are also sent to Google Fact Check Tools, and web-source requests contact the relevant sites. Avoid submitting private or sensitive material unless you are comfortable sharing it with those services.

## Improvements still to build

1. **Database and history:** Choose a database, save checks and their evidence, and connect the sidebar history to stored results. Define retention and deletion behavior before storing user content.
2. **More reliable evidence:** Improve source relevance and quotation context, handle more accessible page formats, and better identify sources that share ownership. Continue to distinguish unavailable evidence from a false claim.
3. **Fresh, independent evaluation:** Prepare a new diverse set that has not guided fixes. Record verdict quality, evidence quality, latency, service failures, and actual provider costs, and compare against suitable baselines.
4. **Speed and cost:** Reduce unnecessary model and source calls, investigate caching, and measure the effect of changes without weakening evidence checks.
5. **Image–text verification:** Once the text workflow is stable, accept an image alongside a claim and assess image context separately. Image provenance and deepfake detection would require additional tools and evaluation.
6. **Maintainability and deployment:** Separate the backend into smaller modules, pin and update dependencies, improve accessibility and responsive browser testing, and add deployment configuration if the project is hosted.
7. **Further research:** Evaluate whether separate language-analysis or adversarial checks add value before using them in verdicts. Social-network profiling, propagation analysis, video, and multilingual verification require separate scope and research.

These are proposed improvements, not features already available.
