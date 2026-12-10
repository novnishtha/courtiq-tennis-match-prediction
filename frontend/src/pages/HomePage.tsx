import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, BarChart3, GitCompare, Sparkles, Target, Database, Sliders, Cpu, FileText } from 'lucide-react'
import { api } from '../lib/api'
import { formatNumber } from '../lib/format'
import type { HealthResponse, ModelInsightsResponse } from '../types/api'
import { CourtGraphic } from '../components/CourtGraphic'
import { MetricCard } from '../components/MetricCard'

export function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [models, setModels] = useState<ModelInsightsResponse | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    api.health(controller.signal).then(setHealth).catch(() => {})
    api.getModelInsights(controller.signal).then(setModels).catch(() => {})
    return () => controller.abort()
  }, [])

  const xgbTest = models?.models.find((m) => m.model_slug === 'xgboost')?.test

  return (
    <div className="space-y-12">
      {/* Hero Section */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        <div className="lg:col-span-7 space-y-5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#EEF2EC] border border-[#DFE5DE] text-xs font-semibold text-[#123D32]">
            <span>ATP Pre-Match Analytics</span>
            {health && <span className="text-[#64736C]">• Archive through {health.local_max_date}</span>}
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold text-[#17241F] tracking-tight leading-[1.12]">
            CourtIQ — Intelligence beyond the baseline.
          </h1>

          <p className="text-base sm:text-lg text-[#64736C] leading-relaxed max-w-2xl">
            Pre-match ATP singles outcome prediction powered by Dynamic-K Elo ratings, 26 leak-free
            pre-match features, TreeSHAP attributions, and grounded AI scouting reports.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              to="/predict"
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-[#123D32] text-white font-semibold text-sm hover:bg-[#0D2E26] transition-colors"
            >
              Predict a Match
              <ArrowRight className="w-4 h-4" aria-hidden="true" />
            </Link>
            <Link
              to="/players"
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-white border border-[#DFE5DE] text-[#17241F] font-semibold text-sm hover:bg-[#EEF2EC] transition-colors"
            >
              Explore Players
            </Link>
          </div>
        </div>

        <div className="lg:col-span-5">
          <CourtGraphic />
        </div>
      </section>

      {/* Verified Dataset & Model Metrics */}
      {(health || xgbTest) && (
        <section aria-label="Verified platform coverage and benchmarks">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {health && (
              <>
                <MetricCard
                  label="ATP Matches Indexed"
                  value={formatNumber(health.total_matches)}
                  sublabel={`${health.local_min_date.slice(0, 4)}–${health.local_max_date.slice(0, 4)} (Hard, Clay, Grass)`}
                />
                <MetricCard
                  label="ATP Players"
                  value={formatNumber(health.total_players)}
                  sublabel="Tour-level singles profiles"
                />
              </>
            )}
            {xgbTest && (
              <>
                <MetricCard
                  label="XGBoost Test Accuracy"
                  value={`${(xgbTest.accuracy * 100).toFixed(1)}%`}
                  sublabel={`2024–2025 holdout (${formatNumber(xgbTest.n_samples)} matches)`}
                  highlight
                />
                <MetricCard
                  label="XGBoost Test ROC-AUC"
                  value={xgbTest.roc_auc.toFixed(3)}
                  sublabel={`Log Loss ${xgbTest.log_loss.toFixed(3)} • Brier ${xgbTest.brier_score.toFixed(3)}`}
                />
              </>
            )}
          </div>
        </section>
      )}

      {/* Core Capabilities */}
      <section className="space-y-4">
        <div>
          <h2 className="text-xl font-bold text-[#17241F]">Analytical Workspace</h2>
          <p className="text-sm text-[#64736C] mt-1">
            Built for transparent pre-match evaluation without post-match leakage or speculative clutter.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <Link
            to="/predict"
            className="group rounded-xl border border-[#DFE5DE] bg-white p-5 hover:border-[#123D32] transition-colors"
          >
            <div className="w-9 h-9 rounded-lg bg-[#EEF2EC] text-[#123D32] flex items-center justify-center mb-3">
              <Target className="w-5 h-5" aria-hidden="true" />
            </div>
            <h3 className="font-bold text-[#17241F] group-hover:text-[#123D32]">Match Predictor</h3>
            <p className="text-xs text-[#64736C] mt-1.5 leading-relaxed">
              Compare any two ATP players across surface, tournament level, format, and round with multi-model consensus.
            </p>
          </Link>

          <Link
            to="/players"
            className="group rounded-xl border border-[#DFE5DE] bg-white p-5 hover:border-[#123D32] transition-colors"
          >
            <div className="w-9 h-9 rounded-lg bg-[#EEF2EC] text-[#123D32] flex items-center justify-center mb-3">
              <BarChart3 className="w-5 h-5" aria-hidden="true" />
            </div>
            <h3 className="font-bold text-[#17241F] group-hover:text-[#123D32]">Player Analytics</h3>
            <p className="text-xs text-[#64736C] mt-1.5 leading-relaxed">
              Inspect career &amp; surface win rates, serve efficiency, ATP ranking trajectories, and recent match logs.
            </p>
          </Link>

          <Link
            to="/h2h"
            className="group rounded-xl border border-[#DFE5DE] bg-white p-5 hover:border-[#123D32] transition-colors"
          >
            <div className="w-9 h-9 rounded-lg bg-[#EEF2EC] text-[#123D32] flex items-center justify-center mb-3">
              <GitCompare className="w-5 h-5" aria-hidden="true" />
            </div>
            <h3 className="font-bold text-[#17241F] group-hover:text-[#123D32]">Head-to-Head</h3>
            <p className="text-xs text-[#64736C] mt-1.5 leading-relaxed">
              Review historical rivalries by surface, past meeting scores, and side-by-side statistical profiles.
            </p>
          </Link>

          <Link
            to="/predict"
            className="group rounded-xl border border-[#DFE5DE] bg-white p-5 hover:border-[#123D32] transition-colors"
          >
            <div className="w-9 h-9 rounded-lg bg-[#EEF2EC] text-[#123D32] flex items-center justify-center mb-3">
              <Sparkles className="w-5 h-5" aria-hidden="true" />
            </div>
            <h3 className="font-bold text-[#17241F] group-hover:text-[#123D32]">AI Scouting Reports</h3>
            <p className="text-xs text-[#64736C] mt-1.5 leading-relaxed">
              Editorial pre-match breakdowns grounded strictly in the ML match brief and TreeSHAP attributions.
            </p>
          </Link>
        </div>
      </section>

      {/* Workflow */}
      <section className="rounded-2xl border border-[#DFE5DE] bg-white p-6 sm:p-8">
        <h2 className="text-xl font-bold text-[#17241F]">How CourtIQ Works</h2>
        <p className="text-sm text-[#64736C] mt-1">
          Every prediction follows a strict chronological, pre-match pipeline.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6 mt-6">
          {[
            {
              icon: Database,
              step: '01',
              title: 'Historical Data',
              desc: 'Cleaned ATP tour-level singles matches (2000–2026) across Hard, Clay, and Grass.',
            },
            {
              icon: Sliders,
              step: '02',
              title: 'Feature Engineering',
              desc: '26 non-redundant pre-match differentials including Dynamic-K/Decay Elo, rolling form, and serve stats.',
            },
            {
              icon: Cpu,
              step: '03',
              title: 'ML Prediction',
              desc: 'XGBoost v3 primary probabilities cross-checked against Logistic Regression and Random Forest.',
            },
            {
              icon: FileText,
              step: '04',
              title: 'AI Interpretation',
              desc: 'TreeSHAP attributions and a grounded brief translated into an editorial scouting report.',
            },
          ].map((item) => (
            <div key={item.step} className="space-y-2">
              <div className="flex items-center gap-2 text-xs font-bold text-[#123D32]">
                <span className="px-2 py-0.5 rounded bg-[#CBE85A] text-[#17241F] tabular-nums">{item.step}</span>
                <item.icon className="w-4 h-4 text-[#64736C]" aria-hidden="true" />
              </div>
              <h3 className="font-bold text-[#17241F] text-sm">{item.title}</h3>
              <p className="text-xs text-[#64736C] leading-relaxed">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
