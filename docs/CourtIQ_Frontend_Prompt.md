# CourtIQ — Frontend Design and Implementation Prompt

## Role and objective
Act as a senior UI/UX designer and frontend engineer. Design and implement CourtIQ, an intelligent tennis analytics and match winner prediction platform, as a polished, responsive web application. The existing project already implements data ingestion, preprocessing, feature engineering, machine learning prediction and LLM-generated analytical reports. RAG is explicitly out of scope. Focus on the presentation layer and integration, not rebuilding the analytical pipeline.

## 1. Inspect the existing project first
- Read the repository structure, README, dependencies, API routes, model interfaces, schemas, existing frontend and report-generation code.
- Identify supported player, match, ranking, historical analytics, prediction and report data, including the actual date coverage and model inputs/outputs.
- Produce a short implementation plan mapping proposed screens to existing functions or endpoints. Identify gaps and assumptions before implementation.
- Preserve existing models, feature engineering, data sources and report logic. Reuse the existing frontend framework if present. If none exists, prefer React + TypeScript + Vite, with Tailwind CSS and a suitable chart library such as Recharts. Use existing backend interfaces; propose minimal adapters only where needed. Do not perform destructive migrations or unrelated refactors.
- Do not invent endpoints, probabilities, statistics, model metrics or analytical results. Clearly label unavailable functionality; use fixtures only for development, never as real results.

## 2. Visual identity
Create a premium sports intelligence experience, combining the editorial clarity of a professional tennis website with the usability of an analytical dashboard. Avoid betting-site aesthetics, excessive gradients, glassmorphism, decorative clutter and generic oversized cards.

Suggested palette (adjust for accessibility):
- Warm off-white background: #F7F8F4
- White surfaces: #FFFFFF
- Deep forest green: #123D32
- Charcoal text: #17241F
- Muted secondary text: #64736C
- Tennis-lime accent: #CBE85A (use dark text on lime)
- Neutral borders: #DFE5DE

Use a modern sans-serif such as Inter or Manrope, tabular numerals for metrics, clear hierarchy, consistent spacing, restrained shadows, subtle rounded corners and generous whitespace. Use subtle tennis-court line motifs and restrained motion. Use licensed imagery only, or abstract CSS/SVG court graphics; do not invent player portraits. Establish reusable design tokens and components.

## 3. Navigation and information architecture
Use a clean top navigation for Home, Predict, Players, Head-to-Head, Insights and About. Place Model Insights within Insights and the AI report within prediction results, with an optional dedicated report view. On mobile, use a compact accessible navigation menu. Keep the main prediction action prominent. Use breadcrumbs where useful. The following pages are proposed; implement only data-supported features, and document any unavailable ones.

### Home
- Hero: CourtIQ — Intelligence beyond the baseline. Briefly explain the platform and provide primary CTA “Predict a Match” and secondary CTA “Explore Players”.
- Create a visually engaging abstract tennis-court graphic or analytical illustration.
- Show verified dataset coverage and model summary metrics only if available; otherwise omit them.
- Introduce prediction, player analytics, head-to-head comparisons and AI match reports.
- Include a concise explanation of the workflow: historical data → feature engineering → ML prediction → AI interpretation.

### Match Predictor (primary experience)
- Two searchable player selectors with disambiguation using available player metadata. Prevent selecting the same player twice.
- Show surface, tournament level, match format and prediction date only when supported by the actual model. Use valid options and clear validation.
- Display selected player summaries side by side, with available rankings, handedness and recent form as appropriate.
- Provide a clear “Generate Prediction” action, loading state and actionable error state.
- Results: show predicted winner and actual model probabilities when available, with a balanced two-player probability bar, relevant match context and comparison metrics. Do not fabricate complementary probabilities if the model output does not justify them. Distinguish estimated probability from certainty or calibrated confidence.
- Present the existing LLM analytical report below the result. Preserve the distinction between ML prediction and LLM interpretation. Do not ask the LLM to independently predict a winner.
- Allow editing inputs and rerunning the prediction. Prevent stale results from being presented as belonging to changed inputs.

### Player Analytics
- Search and select players; display available profile details and ranking as of the relevant date.
- Present supported metrics such as win/loss record, surface-specific win rates, recent form, ranking history and historical serve statistics.
- Use line charts for ranking history (lower rank is better), bar charts for surface performance and compact recent-match tables.
- Provide time and surface filters where supported. Show sample sizes, date ranges and missing-data states.

### Head-to-Head
- Two player selectors and a balanced comparison layout.
- Display historical head-to-head record, surface breakdown, recent meetings and relevant comparable metrics where available.
- Use grouped horizontal bars or aligned metric rows. Clearly distinguish zero previous meetings from missing data.
- Offer a shortcut to the predictor with the selected players carried over.

### Tournament and historical insights
- Show year-wise match counts, tournament-level distribution, surface distribution and other supported historical trends.
- Provide year, surface and tournament filters when the data interface supports them.
- Clearly distinguish historical data (including Carpet where present) from surfaces supported by the current prediction model. Reflect actual implemented inclusion/exclusion rules for Davis Cup and Olympics rather than assuming them.
- Label incomplete seasons and show the actual latest available data date. Do not present historical archive data as live results.

### AI analytical report
- Render the existing report in a readable, editorial format with clear headings, key takeaways and supporting metrics where provided.
- Preserve report content and meaning; do not manufacture sections or explanations absent from the response. If structured sections exist, use them; otherwise render sanitized Markdown.
- Show report generation/loading/failure states independently of prediction so a report failure does not hide a valid prediction.
- Clearly identify AI-generated interpretation and its limitations. Only show feature importance or attribution when produced by the actual system; do not imply the LLM has access to model internals unless it does.
- Add copy and print-friendly report functionality if feasible without changing the backend.

### Model Insights and About
- Explain the actual implemented model(s), feature groups, evaluation approach, metrics and limitations. Use real evaluation artifacts only.
- Explain pre-match prediction and how historical statistics are used. Do not expose post-match data as if known before the predicted match.
- Show a concise architecture diagram reflecting the existing pipeline, with no RAG component.
- Include actual dataset attribution, project credits and repository links when available. Do not invent names or licensing terms.

## 4. UX and data visualization requirements
- Desktop-first analytical layout that adapts gracefully to tablet and mobile (test approximately 1440, 768 and 390 px widths).
- Accessible keyboard navigation, visible focus states, semantic labels, adequate contrast and reduced-motion support. Never rely solely on color to communicate outcomes.
- Use consistent chart scales, legends, units, tooltips, denominators and date labels. Avoid misleading axes and decorative charts. Provide readable table or text alternatives where appropriate.
- Use skeleton loaders, meaningful empty states, validation messages, retry controls and graceful handling of network failures. No inert buttons or placeholder links in production.
- Use responsive tables and avoid page-wide horizontal overflow. Keep mobile prediction inputs and results easy to navigate.
- Format numerical precision consistently. Distinguish unavailable values from zero. Show data freshness and sample sizes where relevant.

## 5. Engineering and integration
- Build reusable components: navigation, player selector, metric card, comparison row, probability visualization, chart container, filter bar, report renderer, loading/empty/error states.
- Centralize API calls, types, formatting and error handling. Match real backend response schemas. Keep UI state separate from backend business logic.
- Debounce player searches if needed; cancel or ignore stale requests. Avoid redundant expensive prediction/report requests.
- Keep API keys and LLM credentials server-side; use environment variables and existing configuration conventions. Never expose secrets in the browser. Sanitize generated report markup.
- Use efficient data retrieval, pagination or aggregation where supported; avoid loading the entire historical dataset into the browser unnecessarily.
- Do not introduce RAG, vector databases, scraping, live-score feeds, authentication or betting features unless separately requested.

## 6. Implementation sequence
1. Repository audit, screen-to-data mapping and design system.
2. App shell, responsive navigation and landing page.
3. End-to-end match predictor and existing LLM report integration (highest priority).
4. Supported player analytics and head-to-head screens.
5. Historical insights, model information and about page.
6. Accessibility, responsiveness, error handling and integration tests.

Keep the first version clean and functional. Prefer fewer complete features over many nonfunctional screens. Do not redesign the backend to satisfy optional visual ideas.

## 7. Acceptance criteria and deliverables
- A working, visually consistent responsive frontend integrated with the existing project.
- Successful prediction and report generation using real backend responses, with clear handling of invalid inputs, unavailable data and failures.
- No fabricated analytics, exposed credentials or regressions to the existing pipeline.
- Test the main flow: select two players → choose supported conditions → predict → inspect report → change inputs → predict again. Also test same-player rejection, network failure, missing statistics and mobile layout.
- Run available build, lint and test commands; report actual results and unresolved issues rather than claiming unverified success.
- Update README with frontend setup, run commands, environment configuration and integration details. Summarize files changed, assumptions, limitations and any proposed backend additions.

Start by inspecting the repository, then implement the core experience. Make design decisions consistent with the visual direction above while prioritizing existing functionality and data integrity.
