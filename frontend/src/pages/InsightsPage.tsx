import { useEffect, useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'
import { Info } from 'lucide-react'
import { api } from '../lib/api'
import { formatNumber, TOURNEY_LEVEL_LABELS } from '../lib/format'
import type { HistoricalInsightsResponse, ModelInsightsResponse, Surface, TourneyLevel } from '../types/api'
import { MetricCard } from '../components/MetricCard'
import { ErrorAlert, LoadingSkeleton } from '../components/StateViews'

export function InsightsPage() {
  const [tab, setTab] = useState<'historical' | 'models'>('historical')
  const [surface, setSurface] = useState<Surface | ''>('')
  const [level, setLevel] = useState<TourneyLevel | ''>('')

  const [hist, setHist] = useState<HistoricalInsightsResponse | null>(null)
  const [histLoading, setHistLoading] = useState(false)
  const [histError, setHistError] = useState<string | null>(null)

  const [models, setModels] = useState<ModelInsightsResponse | null>(null)
  const [modelsLoading, setModelsLoading] = useState(false)
  const [modelsError, setModelsError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    setHistLoading(true)
    setHistError(null)
    api
      .getHistoricalInsights({ surface, tourney_level: level }, controller.signal)
      .then(setHist)
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setHistError((err as Error).message || 'Failed to load historical insights.')
        }
      })
      .finally(() => setHistLoading(false))
    return () => controller.abort()
  }, [surface, level])

  useEffect(() => {
    const controller = new AbortController()
    setModelsLoading(true)
    setModelsError(null)
    api
      .getModelInsights(controller.signal)
      .then(setModels)
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setModelsError((err as Error).message || 'Failed to load model benchmarks.')
        }
      })
      .finally(() => setModelsLoading(false))
    return () => controller.abort()
  }, [])

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#17241F]">Insights &amp; Benchmarks</h1>
          <p className="text-sm text-[#64736C] mt-1">
            Explore ATP historical archive coverage and Version 3 model evaluation metrics.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-[#DFE5DE] bg-white p-1" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'historical'}
            onClick={() => setTab('historical')}
            className={`px-4 py-2 rounded-lg text-xs font-semibold transition-colors ${
              tab === 'historical' ? 'bg-[#123D32] text-white' : 'text-[#64736C] hover:text-[#17241F]'
            }`}
          >
            Historical Archive
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'models'}
            onClick={() => setTab('models')}
            className={`px-4 py-2 rounded-lg text-xs font-semibold transition-colors ${
              tab === 'models' ? 'bg-[#123D32] text-white' : 'text-[#64736C] hover:text-[#17241F]'
            }`}
          >
            Model Insights (v3)
          </button>
        </div>
      </div>

      {tab === 'historical' && (
        <div className="space-y-6">
          {/* Filters */}
          <div className="rounded-xl border border-[#DFE5DE] bg-white p-4 flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-2">
              <label htmlFor="hist-surface" className="text-xs font-semibold text-[#64736C]">Surface:</label>
              <select
                id="hist-surface"
                value={surface}
                onChange={(e) => setSurface(e.target.value as Surface | '')}
                className="px-3 py-1.5 rounded-lg border border-[#DFE5DE] text-xs bg-white"
              >
                <option value="">All Supported (Hard, Clay, Grass)</option>
                <option value="Hard">Hard</option>
                <option value="Clay">Clay</option>
                <option value="Grass">Grass</option>
              </select>
            </div>

            <div className="flex items-center gap-2">
              <label htmlFor="hist-level" className="text-xs font-semibold text-[#64736C]">Tournament Level:</label>
              <select
                id="hist-level"
                value={level}
                onChange={(e) => setLevel(e.target.value as TourneyLevel | '')}
                className="px-3 py-1.5 rounded-lg border border-[#DFE5DE] text-xs bg-white"
              >
                <option value="">All Included Levels</option>
                {(['G', 'M', 'A', 'F'] as TourneyLevel[]).map((l) => (
                  <option key={l} value={l}>{TOURNEY_LEVEL_LABELS[l]}</option>
                ))}
              </select>
            </div>
          </div>

          {histLoading && <LoadingSkeleton rows={4} />}
          {histError && <ErrorAlert message={histError} />}

          {hist && !histLoading && (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <MetricCard
                  label="Filtered Matches"
                  value={formatNumber(hist.total_matches)}
                  sublabel={`Date range ${hist.min_date} to ${hist.max_date}`}
                />
                <MetricCard
                  label="Latest Archive Date"
                  value={hist.max_date}
                  sublabel="2026 season is partial/incomplete"
                />
                <MetricCard
                  label="Model Surfaces"
                  value="Hard • Clay • Grass"
                  sublabel="Carpet, Davis Cup & Olympics excluded"
                />
              </div>

              <div className="rounded-xl border border-[#DFE5DE] bg-white p-5">
                <h2 className="text-base font-bold text-[#17241F]">Matches by Year &amp; Surface</h2>
                <p className="text-xs text-[#64736C] mt-0.5 mb-4">
                  Note: 2026 reflects an incomplete season through {hist.max_date}.
                </p>
                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={hist.by_year} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E8ECE6" vertical={false} />
                      <XAxis dataKey="year" tick={{ fontSize: 11, fill: '#64736C' }} />
                      <YAxis tick={{ fontSize: 11, fill: '#64736C' }} />
                      <Tooltip contentStyle={{ borderRadius: '8px', border: '1px solid #DFE5DE', fontSize: '12px' }} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar dataKey="Hard" stackId="a" fill="#245B7A" />
                      <Bar dataKey="Clay" stackId="a" fill="#B85C38" />
                      <Bar dataKey="Grass" stackId="a" fill="#2A6F4E" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="rounded-xl border border-[#DFE5DE] bg-white p-5">
                  <h3 className="text-base font-bold text-[#17241F] mb-3">Surface Distribution</h3>
                  <div className="space-y-2.5 text-sm">
                    {hist.by_surface.map((s) => (
                      <div key={s.surface} className="flex items-center justify-between py-1.5 border-b border-[#F0F3EE] last:border-b-0">
                        <span className="font-medium text-[#17241F]">{s.surface}</span>
                        <span className="tabular-nums text-[#64736C]">{formatNumber(s.count)} matches</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-xl border border-[#DFE5DE] bg-white p-5">
                  <h3 className="text-base font-bold text-[#17241F] mb-3">Tournament Level Distribution</h3>
                  <div className="space-y-2.5 text-sm">
                    {hist.by_level.map((lv) => (
                      <div key={lv.level} className="flex items-center justify-between py-1.5 border-b border-[#F0F3EE] last:border-b-0">
                        <span className="font-medium text-[#17241F]">{lv.label} ({lv.level})</span>
                        <span className="tabular-nums text-[#64736C]">{formatNumber(lv.count)} matches</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-[#DFE5DE] bg-[#EEF2EC] p-4 flex items-start gap-2.5 text-xs text-[#17241F]">
                <Info className="w-4 h-4 text-[#123D32] shrink-0 mt-0.5" aria-hidden="true" />
                <span>{hist.exclusions_note}</span>
              </div>
            </>
          )}
        </div>
      )}

      {tab === 'models' && (
        <div className="space-y-6">
          {modelsLoading && <LoadingSkeleton rows={4} />}
          {modelsError && <ErrorAlert message={modelsError} />}

          {models && !modelsLoading && (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <MetricCard
                  label="Training Split"
                  value={models.splits.train.years}
                  sublabel={`${formatNumber(models.splits.train.n_samples)} matches`}
                />
                <MetricCard
                  label="Validation Split"
                  value={models.splits.validation.years}
                  sublabel={`${formatNumber(models.splits.validation.n_samples)} matches`}
                />
                <MetricCard
                  label="Holdout Test Split"
                  value={models.splits.test.years}
                  sublabel={`${formatNumber(models.splits.test.n_samples)} matches`}
                  highlight
                />
              </div>

              {/* Overall v3 Benchmarks */}
              <div className="rounded-xl border border-[#DFE5DE] bg-white p-5">
                <h2 className="text-base font-bold text-[#17241F] mb-3">
                  Version 3 Overall Validation &amp; Test Metrics
                </h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs sm:text-sm text-left">
                    <thead className="text-xs text-[#64736C] border-b border-[#DFE5DE]">
                      <tr>
                        <th className="py-2.5 pr-3 font-medium">Model</th>
                        <th className="py-2.5 pr-3 font-medium">Split</th>
                        <th className="py-2.5 pr-3 font-medium">Accuracy</th>
                        <th className="py-2.5 pr-3 font-medium">ROC-AUC</th>
                        <th className="py-2.5 pr-3 font-medium">Log Loss</th>
                        <th className="py-2.5 pr-3 font-medium">Brier Score</th>
                        <th className="py-2.5 font-medium">F1 Score</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F0F3EE] tabular-nums">
                      {models.models.flatMap((m) => [
                        { model: m.model_name, split: `Validation (${m.val_years})`, ...m.validation },
                        { model: m.model_name, split: `Test (${m.test_years})`, ...m.test },
                      ]).map((row, idx) => (
                        <tr key={idx}>
                          <td className="py-2.5 pr-3 font-semibold text-[#17241F]">{row.model}</td>
                          <td className="py-2.5 pr-3 text-[#64736C]">{row.split}</td>
                          <td className="py-2.5 pr-3">{(row.accuracy * 100).toFixed(2)}%</td>
                          <td className="py-2.5 pr-3">{row.roc_auc.toFixed(4)}</td>
                          <td className="py-2.5 pr-3">{row.log_loss.toFixed(4)}</td>
                          <td className="py-2.5 pr-3">{row.brier_score.toFixed(4)}</td>
                          <td className="py-2.5">{row.f1_score.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Test by Surface */}
              <div className="rounded-xl border border-[#DFE5DE] bg-white p-5">
                <h2 className="text-base font-bold text-[#17241F] mb-3">
                  Test Set Performance by Surface (2024–2025)
                </h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs sm:text-sm text-left">
                    <thead className="text-xs text-[#64736C] border-b border-[#DFE5DE]">
                      <tr>
                        <th className="py-2.5 pr-3 font-medium">Model</th>
                        <th className="py-2.5 pr-3 font-medium">Surface</th>
                        <th className="py-2.5 pr-3 font-medium">Matches</th>
                        <th className="py-2.5 pr-3 font-medium">Accuracy</th>
                        <th className="py-2.5 pr-3 font-medium">ROC-AUC</th>
                        <th className="py-2.5 font-medium">Log Loss</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F0F3EE] tabular-nums">
                      {models.models.flatMap((m) =>
                        (['Hard', 'Clay', 'Grass'] as Surface[]).map((surf) => {
                          const sm = m.test_by_surface[surf]
                          return (
                            <tr key={`${m.model_slug}-${surf}`}>
                              <td className="py-2.5 pr-3 font-semibold text-[#17241F]">{m.model_name}</td>
                              <td className="py-2.5 pr-3 text-[#64736C]">{surf}</td>
                              <td className="py-2.5 pr-3">{formatNumber(sm.n_samples)}</td>
                              <td className="py-2.5 pr-3">{(sm.accuracy * 100).toFixed(2)}%</td>
                              <td className="py-2.5 pr-3">{sm.roc_auc.toFixed(4)}</td>
                              <td className="py-2.5">{sm.log_loss.toFixed(4)}</td>
                            </tr>
                          )
                        })
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Top Feature Importance */}
              <div className="rounded-xl border border-[#DFE5DE] bg-white p-5">
                <h2 className="text-base font-bold text-[#17241F]">
                  XGBoost (v3) Global Feature Importance (Top 12)
                </h2>
                <p className="text-xs text-[#64736C] mt-0.5 mb-4">
                  Relative split gain across the 26 pre-match differential features.
                </p>
                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={models.feature_importance.slice(0, 12)}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E8ECE6" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11, fill: '#64736C' }} />
                      <YAxis type="category" dataKey="feature" width={190} tick={{ fontSize: 11, fill: '#17241F' }} />
                      <Tooltip
                        formatter={(val: number) => [val.toFixed(4), 'Importance']}
                        contentStyle={{ borderRadius: '8px', border: '1px solid #DFE5DE', fontSize: '12px' }}
                      />
                      <Bar dataKey="importance" fill="#123D32" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  )
}
