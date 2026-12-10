# CourtIQ — Deployment & Production Architecture

This document describes the production architecture, tools, technologies, and deployment setup for **CourtIQ** (ATP Pre-Match Tennis Analytics & Match Winner Prediction Platform).

---

## 1. System Overview

CourtIQ separates its presentation layer, machine learning API, and relational database into three independent tiers:

1. **Frontend (Vercel):** A responsive React + TypeScript web application served globally over HTTPS.
2. **Backend API (Docker + FastAPI):** A containerized Python service that runs pre-match feature computation, machine learning inference (XGBoost, Logistic Regression, Random Forest), TreeSHAP explanations, and AI scouting report generation.
3. **Database (Neon PostgreSQL):** A managed cloud PostgreSQL database storing cleaned ATP player profiles, surface statistics, historical matches (2000–2026), and ATP ranking history.

```text
User Browser
   │
   ▼ HTTPS
Vercel (React + TypeScript + Vite Frontend)
   │
   ▼ HTTPS REST API (/api/*)
Cloudflare Tunnel / Container Host
   │
   ▼ Port 8000
Docker Container (Python 3.11 + FastAPI + Uvicorn + XGBoost v3)
   │
   ▼ SSL (psycopg + SQLAlchemy)
Neon Cloud PostgreSQL (players, player_surface_stats, matches, rankings)
```

---

## 2. Tools & Technologies Used

### Frontend
- **React 19 & TypeScript:** Component-based UI with strict static type checking.
- **Vite:** Fast development server and production bundler (`tsc -b && vite build`).
- **Tailwind CSS v4:** Utility-first styling with a custom sports-analytics color palette.
- **Recharts:** Interactive data visualizations (TreeSHAP feature bars, ATP ranking history line charts, surface performance charts, and historical tour trends).
- **React Router:** Client-side navigation across Home, Predict, Players, Head-to-Head, Insights, and About pages.
- **Marked & DOMPurify:** Safe, sanitized Markdown rendering for AI scouting reports.
- **Vercel:** Cloud hosting for the static production bundle with SPA rewrite rules (`frontend/vercel.json`).

### Backend & Machine Learning
- **Python 3.11:** Core backend runtime.
- **FastAPI & Uvicorn:** High-performance REST API framework with automatic schema validation (Pydantic) and CORS support.
- **XGBoost, Scikit-learn, Pandas, NumPy, SciPy:** Powers the Version 3 pre-match prediction engine (26 non-redundant features, Dynamic-K/Inactivity-Decay Elo, and TreeSHAP per-match feature attributions).
- **LLM Integration (`backend/ml/llm_explainer.py`):** Generates readable pre-match scouting reports and Q&A responses using Gemini, OpenAI-compatible APIs, or a deterministic grounded template fallback.

### Database
- **PostgreSQL 16 (Neon Cloud):** Managed serverless PostgreSQL database with SSL enabled (`sslmode=require`).
- **SQLAlchemy & Psycopg 3 (`psycopg[binary]`):** Connection pooling and fast bulk data loading via PostgreSQL `COPY FROM STDIN`.
- **Stored Dataset Scale:**
  - `players`: 1,666 ATP player profiles & Dynamic Elo ratings
  - `player_surface_stats`: 3,384 surface-specific player records
  - `matches`: 70,035 cleaned ATP tour-level singles matches (2000–2026)
  - `rankings`: 805,316 historical ATP ranking snapshots

### Containerization, Networking & Version Control
- **Docker & Docker Compose:** Packages the FastAPI backend, ML dependencies (`libgomp1`, `xgboost`, `scikit-learn`), and trained `v3` models into a portable container (`backend/Dockerfile`).
- **Cloudflare Tunnel (`cloudflared`):** Provides an encrypted HTTPS endpoint that routes public API traffic securely to the containerized backend.
- **Git & GitHub:** Source control and automated deployment trigger for Vercel.

---

## 3. Repository Structure

```text
tennis-match-prediction-system/
├── backend/
│   ├── api/                 # FastAPI server (server.py)
│   ├── ml/                  # ML pipeline, inference engine, and LLM explainer
│   ├── models/v3/           # Trained v3 models (XGBoost, Logistic Regression, Random Forest)
│   ├── reports/models_v3/   # Validation/test metrics and feature importance artifacts
│   ├── scripts/             # Data pipeline, training, and CLI scripts
│   ├── Dockerfile           # Production backend container definition
│   └── requirements.txt     # Production Python dependencies
├── database/
│   ├── db.py                # PostgreSQL schema, indexes, and connection engine
│   └── migrate_to_postgres.py # Bulk COPY migration script
├── frontend/
│   ├── src/                 # React pages, components, API client, and types
│   └── vercel.json          # Vercel SPA routing configuration
├── docs/                    # Project documentation and notebooks
├── docker-compose.yml       # Container orchestration for API and PostgreSQL
├── .env.example             # Environment variable template
└── .gitignore
```

---

## 4. Production Setup Steps

### Step 1: Database Setup (Neon PostgreSQL)
1. Create a PostgreSQL 16 project on **Neon** and copy the pooled SSL connection string.
2. Add `DATABASE_URL` to `.env`:
   ```env
   DATABASE_URL=postgresql://<user>:<password>@<host>/<dbname>?sslmode=require
   ```
3. Run the migration script to create tables, build indexes, and upload the dataset:
   ```powershell
   python database/migrate_to_postgres.py
   ```

### Step 2: Backend Container (Docker)
1. Configure environment variables in `.env`:
   - `DATABASE_URL`: Neon PostgreSQL connection string
   - `CORS_ORIGINS`: Deployed Vercel frontend URL
   - Optional keys: `GEMINI_API_KEY`, `OPENAI_API_KEY`, `TENNIS_API_KEY`
2. Build and start the containerized API:
   ```powershell
   docker compose up --build -d api
   ```
3. Verify the service is healthy at `http://localhost:8000/api/health`.
4. Expose the HTTPS endpoint using Cloudflare Tunnel (`cloudflared tunnel --url http://localhost:8000`) or a cloud container host.

### Step 3: Frontend Deployment (Vercel)
1. Push the repository to GitHub.
2. Import the repository in **Vercel** with:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Set the environment variable `VITE_API_BASE_URL` to the HTTPS backend URL and deploy.

---

## 5. Security & Data Integrity Practices
- **Server-Side Secrets:** All database credentials (`DATABASE_URL`) and external API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `TENNIS_API_KEY`) are stored strictly on the backend and excluded from Git via `.gitignore`.
- **XSS Protection:** AI-generated Markdown reports are sanitized on the client with `DOMPurify` before rendering.
- **CORS Policy:** The FastAPI backend restricts cross-origin requests to configured frontend origins and `*.vercel.app` deployments.
