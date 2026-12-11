# Roam — a trip worth taking

A travel-journal-inspired Streamlit app with a plain-Python Groq agent team. Plan trips to any city, ask general travel questions, and use real weather and currency APIs. The Lahore scenario is a test case, not a hard-coded destination.

## Start locally

Requires Python 3.12+ and an internet connection.

```powershell
cd path/to/roam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or run ./start.ps1 from PowerShell. Open http://127.0.0.1:8501 in your browser.

Your [Groq API key](https://console.groq.com/keys) is automatically loaded from the .env file (GROQ_API_KEY=your-key). Keys and technical connection settings are handled automatically and removed from the UI.

On macOS/Linux, use .venv/bin/python in place of .venv/Scripts/python.exe.

## What you can do

- **Chatbot Concierge:** Chat naturally with Roam to plan new trips, adjust itineraries, explore destinations, or ask packing and travel questions.
- **Trip Notes in Sidebar:** Generated trips are pinned to the sidebar with an overview card, live destination weather from Open-Meteo, converted budget in PKR & USD, day-by-day expandable schedule, and practical travel tips.
- **Live Travel Tools:** Use real-time weather and currency conversion tools seamlessly both inside chat planning and on-demand via the sidebar quick tools widget.
- **Clean Traveler Experience:** Technical internals (such as raw JSON dumps, LLM call counts, and agent hand-offs) are removed for a polished, distraction-free travel interface.
- **Download Travel Notes:** Export your complete itinerary as Markdown or structured JSON directly from the sidebar.
Weather covers only the dates returned by the API. Future departure dates outside that range do not have a live forecast. Cities are geocoded to the first matching result; enter `City, Country` and check the resolved location. Travel prices are model estimates, not hotel, airfare or activity quotes. Currency rates are published daily and cached for one hour. General advice is model knowledge unless a tool supports it; no web-search or booking API is included. Check official sources for changing entry rules and availability.

## Lab backend: one reusable file

`trip_planner.py` contains numbered cell sections for all backend requirements. It imports no agent framework or Streamlit. Additional standard-library modules and `requests` support live APIs and CLI execution, as authorized in the updated brief.

1. `get_weather(city)` and `convert_currency(amount, to)` live in `LAB_TOOLS`.
2. `Agent` sends JSON requests to Groq; `RunContext` owns isolated per-run state.
3. `ToolAgent(Agent)` performs the JSON action loop, rejects tools outside the allow-list, returns errors as messages and stops at eight steps.
4. `LAB_WORKERS` includes Budget, Writer and Reviewer. `LAB_PLANNER` produces a JSON plan. `plan_trip(goal)` validates its worker list and trip fields.
5. `orchestrate_trip(goal)` delegates, passes context/evidence, runs initial review plus at most two revisions, prints hand-offs and returns call counts.

Budget must actually call both weather for the trip city and conversion of the whole PKR budget to USD. Reviewer approval is independently gated by day coverage, valid cost amounts, sum arithmetic and the budget limit. Failed live data yields `DATA_UNAVAILABLE`, not an approved plan. Exhausted review yields `NEEDS_REVISION`; malformed output or transport failures produce actionable errors.

The reviewer returns JSON with `verdict: "APPROVED"` or `verdict: "REVISE"` and a list of fixes. The transcript makes all hand-offs visible. The planner's question mode delegates to a tool-enabled Writer; it does not force unrelated travel questions through a full trip workflow.

### Test tools directly (no key)

```powershell
python trip_planner.py --tools
```

Equivalent Python calls:

```python
from trip_planner import get_weather, convert_currency
print(get_weather("Lahore, Pakistan"))
print(convert_currency(60000, "USD"))
```

### Run the requested scenario

```powershell
python trip_planner.py "3 days in Lahore for 2 people, budget PKR 60,000"
```

Or:

```python
from trip_planner import orchestrate_trip
result = orchestrate_trip("3 days in Lahore for 2 people, budget PKR 60,000")
print(result["status"], result["llm_calls"])
```

Other examples:

```powershell
python trip_planner.py "5 days in Istanbul for 2 people, budget PKR 350000, excluding flights"
python trip_planner.py "What should I pack for a walking-focused city break?"
python trip_planner.py "What is the weather in Kyoto, Japan?"
```

Budgets are denominated in PKR. If a free-text request uses another currency, the planner asks for its PKR equivalent. The default model is `qwen/qwen3.8-27b`; change it in settings or `GROQ_MODEL` to a Groq model supporting JSON mode.

### LLM-call accounting

Each SDK completion attempt increments the counter. SDK automatic retries are disabled. A normal first-pass trip has **6 calls**: Planner (1), Budget (3: weather action, conversion action, final), Writer (1), Reviewer (1). Additional JSON repairs, tool actions or review revisions increase this count. This is a baseline demonstrated with a scripted client, not a guarantee about live model behavior. A full three-review scripted run uses 16 calls. Failed request attempts are counted too and shown in the UI/CLI log. Direct HTTP tool requests do not count as LLM calls.

## Verification

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

Automated tests use explicitly injected deterministic responses; the shipped runtime never uses fake weather/rates or a fake LLM. Tests cover tools, API errors, JSON repair, allow-lists, bounded loops, review feedback, failed tool provenance, numeric/day validation, general questions, per-run state and Streamlit input behavior.

During development, real Open-Meteo and ExchangeRate-API calls succeeded for the Lahore scenario. The user-provided .env key was subsequently loaded and accepted by Groq. Simple JSON requests succeeded. A full live itinerary run was interrupted by provider rate limits; end-to-end approval is not yet verified. The default model was changed to qwen/qwen3.8-27b after checking account-accessible models. Short provider rate limits are retried at most twice, with every attempt counted.

## Files

- `app.py` — Streamlit interface, session chat, rendering and downloads.
- `trip_planner.py` — standalone backend and CLI.
- `styles.css`, `assets/` — custom styling and bundled imagery/fonts.
- `.streamlit/config.toml` — local server and theme defaults.
- `tests/` — deterministic backend and UI checks.
- `start.ps1`, `requirements*.txt` — installation and launch.

## Sources and attribution

- [Open-Meteo weather documentation](https://open-meteo.com/en/docs), [geocoding documentation](https://open-meteo.com/en/docs/geocoding-api); location data from [GeoNames](https://www.geonames.org/). The public weather endpoint is for non-commercial use under its current terms; check the provider's licensing before commercial deployment.
- [ExchangeRate-API open access documentation](https://www.exchangerate-api.com/docs/free); attribution is displayed in the app. [Rates by ExchangeRate-API](https://www.exchangerate-api.com/).
- [Groq model documentation](https://console.groq.com/docs/models).
- Mountain photograph: [Unsplash image source](https://images.unsplash.com/photo-1464822759023-fed622ff2c3b), [Unsplash license](https://unsplash.com/license). Illustrative travel imagery, not a photograph of the selected destination.
- DM Sans and DM Serif Display: Google Fonts, SIL Open Font License; license texts bundled in `assets/`.
