# CourtIQ — ATP Pre-Match Tennis Prediction & Analytics Platform

CourtIQ is a pre-match ATP singles outcome prediction and analytics platform powered by Dynamic-K/Decay Elo ratings, 26 non-redundant pre-match features, TreeSHAP attributions, and grounded AI scouting reports.

## Project Structure

```text
tennis-match-prediction-system/
├── backend/
│   ├── api/                 # FastAPI entrypoint (server.py)
│   ├── ml/                  # Core ML, feature engineering, inference & LLM explainer
│   ├── models/v3/           # Trained v3 models (XGBoost, Logistic Regression, Random Forest)
│   ├── reports/models_v3/   # Evaluation metrics & feature importance artifacts
│   ├── scripts/             # Training, data pipeline & CLI scripts
│   ├── Dockerfile           # Production container for the FastAPI + ML backend
│   └── requirements.txt
├── database/
│   ├── db.py                # PostgreSQL SQLAlchemy/psycopg connection & schema
│   └── migrate_to_postgres.py
├── frontend/
│   ├── src/                 # React 19 + TypeScript + Vite + Tailwind + Recharts
│   └── vercel.json          # Vercel SPA routing config
├── docs/                    # Architecture notes, notebooks & prompt specs
├── docker-compose.yml       # Local PostgreSQL + FastAPI containers
├── .env.example
└── .gitignore
```

## Running Locally

### 1. Start the Backend (from `code/`)
```powershell
.venv\Scripts\python.exe -m uvicorn backend.api.server:app --app-dir tennis-match-prediction-system --host 127.0.0.1 --port 8000
```

### 2. Start the Frontend
```powershell
cd tennis-match-prediction-system\frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`.

### 3. Docker & Cloud Deployment
- **Local Docker**: From `tennis-match-prediction-system/`, run `docker compose up --build -d`.
- **PostgreSQL Migration**: Set `DATABASE_URL` in `.env` and run `.venv\Scripts\python.exe tennis-match-prediction-system\database\migrate_to_postgres.py`.
- **Backend (Render / Railway)**: Deploy using `backend/Dockerfile` with build context `.`, setting `DATABASE_URL` and `CORS_ORIGINS`.
- **Frontend (Vercel)**: Set **Root Directory** to `frontend`, Framework Preset **Vite**, and `VITE_API_BASE_URL` to your deployed backend URL.
