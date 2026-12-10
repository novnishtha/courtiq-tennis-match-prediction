import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  Cell,
} from 'recharts'
import { ArrowLeftRight, Play, AlertTriangle, MessageSquare, Send } from 'lucide-react'
import { api } from '../lib/api'
import { formatHand, formatPct, formatRank, ROUND_LABELS, TOURNEY_LEVEL_LABELS } from '../lib/format'
import type {
  MatchFormat,
  PlayerSummary,
  PredictResponse,
  ReportProvider,
  ReportResponse,
  RoundName,
  Surface,
  TourneyLevel,
} from '../types/api'
import { PlayerSelector } from '../components/PlayerSelector'
import { ProbabilityBar } from '../components/ProbabilityBar'
import { ComparisonRow } from '../components/ComparisonRow'
import { ReportRenderer } from '../components/ReportRenderer'
import { ErrorAlert, LoadingSkeleton } from '../components/StateViews'
import { MetricCard } from '../components/MetricCard'

const SURFACES: Surface[] = ['Hard', 'Clay', 'Grass']
const LEVELS: TourneyLevel[] = ['G', 'M', 'A', 'F']
const ROUNDS: RoundName[] = ['F', 'SF', 'QF', 'R16', 'R32', 'R64', 'R128', 'RR', 'BR', 'ER']

interface ChatMsg {
  role: 'user' | 'assistant'
  content: string
}

export function PredictPage() {
  const [searchParams] = useSearchParams()
  const [p1, setP1] = useState<PlayerSummary | null>(null)
  const [p2, setP2] = useState<PlayerSummary | null>(null)
  const [surface, setSurface] = useState<Surface>('Hard')
  const [tourneyLevel, setTourneyLevel] = useState<TourneyLevel>('G')
  const [bestOf, setBestOf] = useState<MatchFormat>(5)
  const [roundName, setRoundName] = useState<RoundName>('F')
  const [provider, setProvider] = useState<ReportProvider>('auto')

  const [predLoading, setPredLoading] = useState(false)
  const [predError, setPredError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [resultSig, setResultSig] = useState<string | null>(null)

  const [reportLoading, setReportLoading] = useState(false)
  const [reportError, setReportError] = useState<string | null>(null)
  const [report, setReport] = useState<ReportResponse | null>(null)

  const [chatHistory, setChatHistory] = useState<ChatMsg[]>([])
  const [chatInput, setChatInput] = useState('')
  const [chatLoading, setChatLoading] = useState(false)

  const predictAbortRef = useRef<AbortController | null>(null)
  const reportAbortRef = useRef<AbortController | null>(null)

  // Preload defaults or URL params (?p1=...&p2=...)
  useEffect(() => {
    const controller = new AbortController()
    const q1 = searchParams.get('p1') || 'Jannik Sinner'
    const q2 = searchParams.get('p2') || 'Carlos Alcaraz'

    Promise.all([
      api.searchPlayers(q1, 5, 0, controller.signal),
      api.searchPlayers(q2, 5, 0, controller.signal),
    ])
      .then(([r1, r2]) => {
        if (r1.items[0]) setP1(r1.items[0])
        if (r2.items[0] && r2.items[0].player_id !== r1.items[0]?.player_id) {
          setP2(r2.items[0])
        } else if (r2.items[1]) {
          setP2(r2.items[1])
        }
      })
      .catch(() => {})

    return () => controller.abort()
  }, [searchParams])

  const currentSig = useMemo(
    () =>
      JSON.stringify({
        p1: p1?.player_id ?? null,
        p2: p2?.player_id ?? null,
        surface,
        tourneyLevel,
        bestOf,
        roundName,
      }),
    [p1?.player_id, p2?.player_id, surface, tourneyLevel, bestOf, roundName]
  )

  const isStale = Boolean(result && resultSig && resultSig !== currentSig)
  const samePlayer = Boolean(p1 && p2 && p1.player_id === p2.player_id)
  const canPredict = Boolean(p1 && p2 && !samePlayer && !predLoading)

  async function fetchReport(predictionId: string, selectedProvider: ReportProvider) {
    reportAbortRef.current?.abort()
    const controller = new AbortController()
    reportAbortRef.current = controller

    setReportLoading(true)
    setReportError(null)
    try {
      const rep = await api.generateReport(
        { prediction_id: predictionId, provider: selectedProvider },
        controller.signal
      )
      setReport(rep)
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setReportError((err as Error).message || 'Failed to generate AI report.')
      }
    } finally {
      setReportLoading(false)
    }
  }

  async function handlePredict(e?: React.FormEvent) {
    e?.preventDefault()
    if (!p1 || !p2 || samePlayer) return

    predictAbortRef.current?.abort()
    const controller = new AbortController()
    predictAbortRef.current = controller

    setPredLoading(true)
    setPredError(null)
    setReport(null)
    setReportError(null)
    setChatHistory([])

    try {
      const res = await api.predictMatch(
        {
          player_1: p1.player_name,
          player_2: p2.player_name,
          surface,
          tourney_level: tourneyLevel,
          best_of: bestOf,
          round_name: roundName,
        },
        controller.signal
      )
      setResult(res)
      setResultSig(currentSig)
      setChatHistory([
        {
          role: 'assistant',
          content: `Analyzed ${res.p1_name} vs ${res.p2_name} on ${res.surface} (Best of ${res.best_of}, ${res.round_name}). Ask about SHAP drivers, upset risks, or surface form.`,
        },
      ])
      void fetchReport(res.prediction_id, provider)
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setPredError((err as Error).message || 'Prediction request failed.')
      }
    } finally {
      setPredLoading(false)
    }
  }

  function handleSwapPlayers() {
    const prev1 = p1
    setP1(p2)
    setP2(prev1)
  }

  async function handleSendChat(questionText?: string) {
    const q = (questionText ?? chatInput).trim()
    if (!q || !result || chatLoading) return
    const nextHistory: ChatMsg[] = [...chatHistory, { role: 'user', content: q }]
    setChatHistory(nextHistory)
    if (!questionText) setChatInput('')
    setChatLoading(true)
    try {
      const res = await api.chatMatch({
        prediction_id: result.prediction_id,
        question: q,
        history: nextHistory.slice(-6),
        provider,
      })
      setChatHistory([...nextHistory, { role: 'assistant', content: res.reply }])
    } catch (err) {
      setChatHistory([
        ...nextHistory,
        { role: 'assistant', content: `Unable to answer right now: ${(err as Error).message}` },
      ])
    } finally {
      setChatLoading(false)
    }
  }

  const shapChartData = useMemo(() => {
    if (!result) return []
    return result.shap_drivers.slice(0, 10).map((d) => ({
      name: d.label,
      value: d.shap_log_odds,
      favors: d.favors,
    }))
  }, [result])

  const surfKey = result ? result.surface.toLowerCase() : 'hard'
  const p1Comp = result ? result.match_brief.player_comparison[result.p1_name] : null
  const p2Comp = result ? result.match_brief.player_comparison[result.p2_name] : null

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#17241F]">Match Predictor</h1>
          <p className="text-sm text-[#64736C] mt-1">
            Select two ATP players and match conditions to compute pre-match probabilities, TreeSHAP drivers, and an AI scouting report.
          </p>
        </div>
      </div>

      {/* Matchup Setup Form */}
      <form
        onSubmit={handlePredict}
        className="rounded-2xl border border-[#DFE5DE] bg-white p-5 sm:p-6 space-y-6"
      >
        <div className="grid grid-cols-1 lg:grid-cols-11 gap-4 items-end">
          <div className="lg:col-span-5">
            <PlayerSelector
              label="Player 1"
              selected={p1}
              onSelect={setP1}
              excludePlayerId={p2?.player_id}
            />
          </div>
          <div className="lg:col-span-1 flex justify-center">
            <button
              type="button"
              onClick={handleSwapPlayers}
              aria-label="Swap Player 1 and Player 2"
              className="p-2.5 rounded-lg border border-[#DFE5DE] text-[#64736C] hover:text-[#123D32] hover:bg-[#F7F8F4]"
            >
              <ArrowLeftRight className="w-4 h-4" />
            </button>
          </div>
          <div className="lg:col-span-5">
            <PlayerSelector
              label="Player 2"
              selected={p2}
              onSelect={setP2}
              excludePlayerId={p1?.player_id}
            />
          </div>
        </div>

        {/* Selected Player Previews */}
        {(p1 || p2) && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              { label: 'Player 1 Profile', player: p1 },
              { label: 'Player 2 Profile', player: p2 },
            ].map(({ label, player }) => (
              <div
                key={label}
                className="rounded-xl border border-[#E6ECE4] bg-[#F7F8F4] px-4 py-3 text-xs flex items-center justify-between gap-3"
              >
                {player ? (
                  <>
                    <div>
                      <div className="font-semibold text-sm text-[#17241F]">
                        {player.player_name} {player.ioc ? `(${player.ioc})` : ''}
                      </div>
                      <div className="text-[#64736C] mt-0.5 tabular-nums">
                        {formatHand(player.hand)} • Career {formatPct(player.win_rate)} ({player.wins}–{player.losses})
                      </div>
                    </div>
                    <div className="text-right tabular-nums shrink-0">
                      <div className="font-bold text-[#123D32]">{formatRank(player.latest_rank)}</div>
                      <div className="text-[#64736C]">Last: {player.last_match_date ?? 'N/A'}</div>
                    </div>
                  </>
                ) : (
                  <span className="text-[#64736C]">{label}: No player selected</span>
                )}
              </div>
            ))}
          </div>
        )}

        {samePlayer && (
          <div role="alert" className="text-xs font-medium text-[#9B3B26] bg-[#FDF6F4] border border-[#E6C5BE] rounded-lg px-3.5 py-2.5">
            Please select two different players to run a prediction.
          </div>
        )}

        {/* Match Conditions */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <label htmlFor="surface-select" className="block text-xs font-semibold uppercase tracking-wider text-[#64736C] mb-1.5">
              Court Surface
            </label>
            <select
              id="surface-select"
              value={surface}
              onChange={(e) => setSurface(e.target.value as Surface)}
              className="w-full px-3 py-2.5 rounded-lg border border-[#DFE5DE] bg-white text-sm text-[#17241F]"
            >
              {SURFACES.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="level-select" className="block text-xs font-semibold uppercase tracking-wider text-[#64736C] mb-1.5">
              Tournament Level
            </label>
            <select
              id="level-select"
              value={tourneyLevel}
              onChange={(e) => setTourneyLevel(e.target.value as TourneyLevel)}
              className="w-full px-3 py-2.5 rounded-lg border border-[#DFE5DE] bg-white text-sm text-[#17241F]"
            >
              {LEVELS.map((lvl) => (
                <option key={lvl} value={lvl}>{TOURNEY_LEVEL_LABELS[lvl]}</option>
              ))}
            </select>
          </div>

          <div>
            <span className="block text-xs font-semibold uppercase tracking-wider text-[#64736C] mb-1.5">
              Match Format
            </span>
            <div className="grid grid-cols-2 gap-2">
              {([5, 3] as MatchFormat[]).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  onClick={() => setBestOf(fmt)}
                  className={`py-2.5 rounded-lg text-sm font-medium border transition-colors ${
                    bestOf === fmt
                      ? 'bg-[#123D32] text-white border-[#123D32]'
                      : 'bg-white text-[#17241F] border-[#DFE5DE] hover:bg-[#F7F8F4]'
                  }`}
                >
                  Best of {fmt}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label htmlFor="round-select" className="block text-xs font-semibold uppercase tracking-wider text-[#64736C] mb-1.5">
              Round
            </label>
            <select
              id="round-select"
              value={roundName}
              onChange={(e) => setRoundName(e.target.value as RoundName)}
              className="w-full px-3 py-2.5 rounded-lg border border-[#DFE5DE] bg-white text-sm text-[#17241F]"
            >
              {ROUNDS.map((r) => (
                <option key={r} value={r}>{ROUND_LABELS[r]} ({r})</option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-[#F0F3EE]">
          <div className="flex items-center gap-2">
            <label htmlFor="report-provider" className="text-xs font-medium text-[#64736C]">
              AI Report Backend:
            </label>
            <select
              id="report-provider"
              value={provider}
              onChange={(e) => setProvider(e.target.value as ReportProvider)}
              className="px-2.5 py-1.5 rounded-lg border border-[#DFE5DE] bg-white text-xs text-[#17241F]"
            >
              <option value="auto">Auto (Server Env)</option>
              <option value="template">Grounded Template (Offline)</option>
              <option value="gemini">Gemini (Server Env)</option>
              <option value="openai">OpenAI Compatible (Server Env)</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={!canPredict}
            className="inline-flex items-center gap-2 px-6 py-3 rounded-xl bg-[#123D32] text-white text-sm font-semibold hover:bg-[#0D2E26] disabled:opacity-45 disabled:cursor-not-allowed transition-colors"
          >
            <Play className="w-4 h-4 fill-current" aria-hidden="true" />
            {predLoading ? 'Running Prediction...' : 'Generate Prediction'}
          </button>
        </div>
      </form>

      {/* Prediction Loading & Error */}
      {predLoading && <LoadingSkeleton rows={4} />}
      {predError && <ErrorAlert title="Prediction error" message={predError} onRetry={() => handlePredict()} />}

      {/* Stale Result Banner */}
      {isStale && !predLoading && (
        <div
          role="status"
          className="rounded-xl border border-[#EAD9A7] bg-[#FBF6E8] px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-sm text-[#6B5313]"
        >
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>Matchup inputs have changed. The results below reflect your previous submission.</span>
          </div>
          <button
            type="button"
            onClick={() => handlePredict()}
            disabled={!canPredict}
            className="px-3 py-1.5 rounded-lg bg-[#123D32] text-white text-xs font-semibold hover:bg-[#0D2E26]"
          >
            Update Prediction
          </button>
        </div>
      )}

      {/* Prediction Results */}
      {result && !predLoading && (
        <div className={`space-y-6 ${isStale ? 'opacity-65 transition-opacity' : ''}`}>
          {/* Top KPI Summary */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <MetricCard
              label="Predicted Winner"
              value={result.predicted_winner}
              sublabel={`${result.surface} • ${TOURNEY_LEVEL_LABELS[result.tourney_level]} • Bo${result.best_of} (${result.round_name})`}
              highlight
            />
            <MetricCard
              label="Model Win Probability"
              value={`${result.confidence_pct.toFixed(1)}%`}
              sublabel={`XGBoost v3 estimate (data through ${result.local_max_date})`}
            />
            <MetricCard
              label="Model Consensus"
              value={result.consensus_label.split(' on ')[0]}
              sublabel={result.consensus_label}
            />
          </div>

          <ProbabilityBar
            p1Name={result.p1_name}
            p2Name={result.p2_name}
            xgbP1Prob={result.xgb_p1_prob}
            lrP1Prob={result.lr_p1_prob}
            rfP1Prob={result.rf_p1_prob}
            predictedWinner={result.predicted_winner}
          />

          {/* SHAP Drivers & Tale of the Tape */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 rounded-xl border border-[#DFE5DE] bg-white p-5">
              <h2 className="text-base font-bold text-[#17241F]">
                Top TreeSHAP Feature Drivers (XGBoost)
              </h2>
              <p className="text-xs text-[#64736C] mt-0.5 mb-4">
                Log-odds impact: positive values favor {result.p1_name}; negative values favor {result.p2_name}.
              </p>

              {shapChartData.length > 0 ? (
                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={shapChartData}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E8ECE6" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11, fill: '#64736C' }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={175}
                        tick={{ fontSize: 11, fill: '#17241F' }}
                      />
                      <Tooltip
                        formatter={(val: number) => [val.toFixed(4), 'SHAP log-odds']}
                        contentStyle={{
                          borderRadius: '8px',
                          border: '1px solid #DFE5DE',
                          fontSize: '12px',
                        }}
                      />
                      <ReferenceLine x={0} stroke="#17241F" strokeWidth={1} />
                      <Bar dataKey="value" radius={[4, 4, 4, 4]}>
                        {shapChartData.map((entry, idx) => (
                          <Cell
                            key={idx}
                            fill={entry.value >= 0 ? '#123D32' : '#B85C38'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-[#64736C]">No significant SHAP attributions recorded.</p>
              )}
            </div>

            {/* Tale of the Tape */}
            {p1Comp && p2Comp && (
              <div className="lg:col-span-5 rounded-xl border border-[#DFE5DE] bg-white p-5">
                <h2 className="text-base font-bold text-[#17241F]">Tale of the Tape</h2>
                <p className="text-xs text-[#64736C] mt-0.5 mb-3">
                  Pre-match comparison as of {result.local_max_date}
                </p>

                <div className="grid grid-cols-3 text-xs font-bold text-[#123D32] pb-2 border-b border-[#DFE5DE] px-3">
                  <span className="truncate">{result.p1_name}</span>
                  <span className="text-center text-[#64736C]">Metric</span>
                  <span className="text-right truncate">{result.p2_name}</span>
                </div>

                <div className="divide-y divide-[#F0F3EE]">
                  <ComparisonRow
                    label="ATP Rank"
                    leftValue={formatRank(p1Comp.atp_rank)}
                    rightValue={formatRank(p2Comp.atp_rank)}
                    leftAdvantage={p1Comp.atp_rank < p2Comp.atp_rank}
                    rightAdvantage={p2Comp.atp_rank < p1Comp.atp_rank}
                  />
                  <ComparisonRow
                    label="Dynamic Overall Elo"
                    leftValue={p1Comp.dyn_elo_overall.toFixed(1)}
                    rightValue={p2Comp.dyn_elo_overall.toFixed(1)}
                    leftAdvantage={p1Comp.dyn_elo_overall > p2Comp.dyn_elo_overall}
                    rightAdvantage={p2Comp.dyn_elo_overall > p1Comp.dyn_elo_overall}
                  />
                  <ComparisonRow
                    label={`Dynamic ${result.surface} Elo`}
                    leftValue={Number(p1Comp[`dyn_elo_${surfKey}`] ?? 1500).toFixed(1)}
                    rightValue={Number(p2Comp[`dyn_elo_${surfKey}`] ?? 1500).toFixed(1)}
                    leftAdvantage={Number(p1Comp[`dyn_elo_${surfKey}`]) > Number(p2Comp[`dyn_elo_${surfKey}`])}
                    rightAdvantage={Number(p2Comp[`dyn_elo_${surfKey}`]) > Number(p1Comp[`dyn_elo_${surfKey}`])}
                  />
                  <ComparisonRow
                    label={`${result.surface} Win %`}
                    leftValue={`${Number(p1Comp[`${surfKey}_win_pct`] ?? 50).toFixed(1)}%`}
                    rightValue={`${Number(p2Comp[`${surfKey}_win_pct`] ?? 50).toFixed(1)}%`}
                    leftAdvantage={Number(p1Comp[`${surfKey}_win_pct`]) > Number(p2Comp[`${surfKey}_win_pct`])}
                    rightAdvantage={Number(p2Comp[`${surfKey}_win_pct`]) > Number(p1Comp[`${surfKey}_win_pct`])}
                  />
                  <ComparisonRow
                    label="Last 5 Form"
                    leftValue={p1Comp.last_5_record}
                    rightValue={p2Comp.last_5_record}
                  />
                  <ComparisonRow
                    label="Overall H2H"
                    leftValue={p1Comp.h2h_wins}
                    rightValue={p2Comp.h2h_wins}
                    leftAdvantage={p1Comp.h2h_wins > p2Comp.h2h_wins}
                    rightAdvantage={p2Comp.h2h_wins > p1Comp.h2h_wins}
                  />
                  <ComparisonRow
                    label="14d Match Load"
                    leftValue={p1Comp.matches_14d}
                    rightValue={p2Comp.matches_14d}
                  />
                  <ComparisonRow
                    label="Last Match"
                    leftValue={p1Comp.last_match_date ?? 'N/A'}
                    rightValue={p2Comp.last_match_date ?? 'N/A'}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Independent AI Analytical Report */}
          <ReportRenderer
            markdown={report?.report_markdown ?? null}
            backendUsed={report?.backend_used ?? null}
            llmError={report?.llm_error ?? null}
            loading={reportLoading}
            error={reportError}
            onRetry={() => fetchReport(result.prediction_id, provider)}
          />

          {/* Recent Matches (Last 5) */}
          <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {[result.p1_name, result.p2_name].map((pname) => {
              const rows = result.match_brief.recent_matches[pname] ?? []
              return (
                <div key={pname} className="rounded-xl border border-[#DFE5DE] bg-white p-5">
                  <h3 className="text-sm font-bold text-[#17241F] mb-3">
                    {pname} — Last {rows.length} Matches
                  </h3>
                  {rows.length === 0 ? (
                    <p className="text-xs text-[#64736C]">No recent matches in archive.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="text-[#64736C] border-b border-[#DFE5DE]">
                          <tr>
                            <th className="py-2 pr-2 font-medium">Date</th>
                            <th className="py-2 pr-2 font-medium">W/L</th>
                            <th className="py-2 pr-2 font-medium">Opponent</th>
                            <th className="py-2 pr-2 font-medium">Surface</th>
                            <th className="py-2 font-medium">Score</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#F0F3EE]">
                          {rows.map((m, idx) => (
                            <tr key={idx}>
                              <td className="py-2 pr-2 tabular-nums text-[#64736C] whitespace-nowrap">{m.date}</td>
                              <td className="py-2 pr-2">
                                <span
                                  className={`inline-block px-1.5 py-0.5 rounded font-semibold ${
                                    m.won
                                      ? 'bg-[#E8F3EC] text-[#1D543A]'
                                      : 'bg-[#FDF6F4] text-[#9B3B26]'
                                  }`}
                                >
                                  {m.won ? 'W' : 'L'}
                                </span>
                              </td>
                              <td className="py-2 pr-2 font-medium text-[#17241F]">{m.opponent}</td>
                              <td className="py-2 pr-2 text-[#64736C]">{m.surface}</td>
                              <td className="py-2 tabular-nums text-[#64736C]">{m.score || '—'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )
            })}
          </section>

          {/* Match Analyst Follow-up Chat */}
          <section className="rounded-xl border border-[#DFE5DE] bg-white p-5 no-print">
            <div className="flex items-center gap-2 mb-3">
              <MessageSquare className="w-4 h-4 text-[#123D32]" aria-hidden="true" />
              <h3 className="text-base font-bold text-[#17241F]">Ask the Match Analyst</h3>
            </div>

            <div className="flex flex-wrap gap-2 mb-4">
              {[
                'Why this prediction?',
                'What are the upset risks?',
                'Compare H2H & surface stats',
                'What do all 3 models say?',
              ].map((qp) => (
                <button
                  key={qp}
                  type="button"
                  onClick={() => handleSendChat(qp)}
                  disabled={chatLoading}
                  className="px-3 py-1.5 rounded-lg border border-[#DFE5DE] bg-[#F7F8F4] text-xs font-medium text-[#17241F] hover:bg-[#EEF2EC]"
                >
                  {qp}
                </button>
              ))}
            </div>

            <div className="space-y-2.5 max-h-64 overflow-y-auto mb-3">
              {chatHistory.map((msg, i) => (
                <div
                  key={i}
                  className={`rounded-lg px-3.5 py-2.5 text-sm ${
                    msg.role === 'user'
                      ? 'bg-[#123D32] text-white ml-8'
                      : 'bg-[#F7F8F4] text-[#17241F] mr-8 border border-[#E6ECE4]'
                  }`}
                >
                  {msg.content}
                </div>
              ))}
              {chatLoading && <div className="text-xs text-[#64736C]">Analyst is thinking...</div>}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault()
                void handleSendChat()
              }}
              className="flex gap-2"
            >
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder={`Ask about ${result.p1_name} vs ${result.p2_name}...`}
                className="flex-1 px-3.5 py-2 rounded-lg border border-[#DFE5DE] text-sm text-[#17241F]"
              />
              <button
                type="submit"
                disabled={chatLoading || !chatInput.trim()}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#123D32] text-white text-sm font-semibold disabled:opacity-45"
              >
                <Send className="w-4 h-4" aria-hidden="true" />
                Send
              </button>
            </form>
          </section>
        </div>
      )}
    </div>
  )
}
