import { useEffect, useState } from 'react'
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts'
import { api } from '../lib/api'
import { formatHand, formatNumber, formatPct, formatRank, SURFACE_COLORS } from '../lib/format'
import type { PlayerDetailResponse, PlayerSummary, Surface } from '../types/api'
import { PlayerSelector } from '../components/PlayerSelector'
import { MetricCard } from '../components/MetricCard'
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews'

export function PlayersPage() {
  const [selected, setSelected] = useState<PlayerSummary | null>(null)
  const [surfaceFilter, setSurfaceFilter] = useState<Surface | ''>('')
  const [detail, setDetail] = useState<PlayerDetailResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    api
      .searchPlayers('Jannik Sinner', 1, 0, controller.signal)
      .then((res) => {
        if (res.items[0]) setSelected(res.items[0])
      })
      .catch(() => {})
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!selected) return
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    api
      .getPlayerDetail(selected.player_id, surfaceFilter, 20, controller.signal)
      .then(setDetail)
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setError((err as Error).message || 'Failed to load player analytics.')
        }
      })
      .finally(() => setLoading(false))
    return () => controller.abort()
  }, [selected?.player_id, surfaceFilter])

  const p = detail?.profile

  return (
    <div className="space-y-8">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#17241F]">Player Analytics</h1>
          <p className="text-sm text-[#64736C] mt-1">
            Inspect career records, surface splits, ATP ranking trajectories, and recent tour matches.
          </p>
        </div>
        <div className="w-full md:w-96">
          <PlayerSelector
            label="Select ATP Player"
            selected={selected}
            onSelect={setSelected}
          />
        </div>
      </div>

      {!selected && (
        <EmptyState
          title="Select a player to inspect analytics"
          description="Use the search box above to find any ATP player in the 2000–2026 archive."
        />
      )}

      {loading && <LoadingSkeleton rows={5} />}
      {error && <ErrorAlert message={error} onRetry={() => setSelected((s) => (s ? { ...s } : null))} />}

      {detail && p && !loading && (
        <div className="space-y-6">
          {/* Profile Header */}
          <section className="rounded-2xl border border-[#DFE5DE] bg-white p-6 flex flex-col md:flex-row md:items-center justify-between gap-6">
            <div>
              <div className="flex flex-wrap items-center gap-2.5">
                <h2 className="text-2xl font-extrabold text-[#17241F]">{p.player_name}</h2>
                {p.ioc && (
                  <span className="px-2 py-0.5 rounded bg-[#EEF2EC] text-[#123D32] text-xs font-bold">
                    {p.ioc}
                  </span>
                )}
              </div>
              <p className="text-sm text-[#64736C] mt-1 tabular-nums">
                {formatHand(p.hand)}
                {p.height_cm ? ` • ${p.height_cm} cm` : ''}
                {p.dob ? ` • Born ${p.dob}` : ''}
                {p.first_match_date && p.last_match_date
                  ? ` • Active ${p.first_match_date.slice(0, 4)}–${p.last_match_date.slice(0, 4)}`
                  : ''}
              </p>
            </div>

            <div className="flex flex-wrap gap-3 text-xs tabular-nums">
              <div className="px-3.5 py-2 rounded-xl bg-[#F7F8F4] border border-[#E6ECE4]">
                <span className="text-[#64736C] block">Latest Rank</span>
                <span className="text-base font-bold text-[#123D32]">{formatRank(p.latest_rank)}</span>
              </div>
              <div className="px-3.5 py-2 rounded-xl bg-[#F7F8F4] border border-[#E6ECE4]">
                <span className="text-[#64736C] block">Career High</span>
                <span className="text-base font-bold text-[#17241F]">{formatRank(p.best_rank)}</span>
              </div>
              <div className="px-3.5 py-2 rounded-xl bg-[#F7F8F4] border border-[#E6ECE4]">
                <span className="text-[#64736C] block">Dynamic Elo</span>
                <span className="text-base font-bold text-[#17241F]">
                  {detail.dyn_elo?.overall ? detail.dyn_elo.overall.toFixed(1) : 'Unavailable'}
                </span>
              </div>
            </div>
          </section>

          {/* Summary KPIs */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricCard
              label="Career Record"
              value={`${p.wins}–${p.losses}`}
              sublabel={`${formatPct(p.win_rate)} across ${formatNumber(p.matches_played)} matches`}
            />
            <MetricCard
              label="Tour Titles"
              value={formatNumber(p.titles_won)}
              sublabel={`${p.grand_slam_titles} Grand Slams • ${p.masters_titles} Masters 1000`}
            />
            <MetricCard
              label="Service Points Won"
              value={formatPct(p.service_pts_won_pct)}
              sublabel={`1st Serve Won ${formatPct(p.first_serve_won_pct)}`}
            />
            <MetricCard
              label="Break Points Saved"
              value={formatPct(p.bp_saved_pct)}
              sublabel={`Ace Rate ${formatPct(p.ace_rate, 2)}`}
            />
          </div>

          {/* Charts: Ranking History & Surface Win Rate */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 rounded-xl border border-[#DFE5DE] bg-white p-5">
              <div className="flex items-center justify-between gap-2 mb-4">
                <div>
                  <h3 className="text-base font-bold text-[#17241F]">ATP Ranking History</h3>
                  <p className="text-xs text-[#64736C]">
                    Lower rank is better (#1 at top) • {detail.ranking_history.length} sampled snapshots
                  </p>
                </div>
              </div>
              {detail.ranking_history.length > 0 ? (
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={detail.ranking_history} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E8ECE6" />
                      <XAxis
                        dataKey="date"
                        tick={{ fontSize: 11, fill: '#64736C' }}
                        minTickGap={36}
                      />
                      <YAxis
                        reversed
                        domain={['dataMin', 'auto']}
                        tick={{ fontSize: 11, fill: '#64736C' }}
                        tickFormatter={(v) => `#${v}`}
                      />
                      <Tooltip
                        formatter={(val: number) => [`#${val}`, 'ATP Rank']}
                        contentStyle={{ borderRadius: '8px', border: '1px solid #DFE5DE', fontSize: '12px' }}
                      />
                      <Line
                        type="monotone"
                        dataKey="rank"
                        stroke="#123D32"
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-[#64736C] py-12 text-center">
                  No ranking history records available for this player.
                </p>
              )}
            </div>

            <div className="lg:col-span-5 rounded-xl border border-[#DFE5DE] bg-white p-5">
              <h3 className="text-base font-bold text-[#17241F]">Surface Performance</h3>
              <p className="text-xs text-[#64736C] mb-4">
                Career win percentage by court surface (with match sample sizes)
              </p>
              {detail.surfaces.length > 0 ? (
                <>
                  <div className="h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={detail.surfaces} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E8ECE6" vertical={false} />
                        <XAxis dataKey="surface" tick={{ fontSize: 12, fill: '#17241F' }} />
                        <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#64736C' }} tickFormatter={(v) => `${v}%`} />
                        <Tooltip
                          formatter={(val: number) => [`${val.toFixed(1)}%`, 'Win Rate']}
                          contentStyle={{ borderRadius: '8px', border: '1px solid #DFE5DE', fontSize: '12px' }}
                        />
                        <Bar dataKey="win_rate" fill="#123D32" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="mt-4 space-y-2 text-xs">
                    {detail.surfaces.map((s) => (
                      <div key={s.surface} className="flex items-center justify-between py-1.5 border-t border-[#F0F3EE]">
                        <span className={`px-2 py-0.5 rounded border font-semibold ${SURFACE_COLORS[s.surface]?.badge ?? ''}`}>
                          {s.surface}
                        </span>
                        <span className="tabular-nums text-[#17241F] font-medium">
                          {s.wins}–{s.losses} ({formatPct(s.win_rate)}) • {s.matches_played} matches
                        </span>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <p className="text-sm text-[#64736C]">No surface statistics available.</p>
              )}
            </div>
          </div>

          {/* Recent Matches Table */}
          <section className="rounded-xl border border-[#DFE5DE] bg-white p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div>
                <h3 className="text-base font-bold text-[#17241F]">Recent Tour Matches</h3>
                <p className="text-xs text-[#64736C]">Archive through {detail.data_coverage.local_max_date}</p>
              </div>
              <div className="flex items-center gap-1.5" role="group" aria-label="Filter matches by surface">
                {(['', 'Hard', 'Clay', 'Grass'] as const).map((s) => (
                  <button
                    key={s || 'all'}
                    type="button"
                    onClick={() => setSurfaceFilter(s)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                      surfaceFilter === s
                        ? 'bg-[#123D32] text-white border-[#123D32]'
                        : 'bg-white text-[#64736C] border-[#DFE5DE] hover:bg-[#F7F8F4]'
                    }`}
                  >
                    {s || 'All Surfaces'}
                  </button>
                ))}
              </div>
            </div>

            {detail.recent_matches.length === 0 ? (
              <p className="text-sm text-[#64736C] py-4">No matches found for this surface filter.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs sm:text-sm text-left">
                  <thead className="text-xs text-[#64736C] border-b border-[#DFE5DE]">
                    <tr>
                      <th className="py-2.5 pr-3 font-medium">Date</th>
                      <th className="py-2.5 pr-3 font-medium">Result</th>
                      <th className="py-2.5 pr-3 font-medium">Opponent</th>
                      <th className="py-2.5 pr-3 font-medium">Tournament</th>
                      <th className="py-2.5 pr-3 font-medium">Surface</th>
                      <th className="py-2.5 pr-3 font-medium">Round</th>
                      <th className="py-2.5 font-medium">Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F0F3EE]">
                    {detail.recent_matches.map((m, idx) => (
                      <tr key={idx}>
                        <td className="py-2.5 pr-3 tabular-nums text-[#64736C] whitespace-nowrap">{m.date}</td>
                        <td className="py-2.5 pr-3">
                          <span
                            className={`inline-block px-2 py-0.5 rounded text-xs font-semibold ${
                              m.won ? 'bg-[#E8F3EC] text-[#1D543A]' : 'bg-[#FDF6F4] text-[#9B3B26]'
                            }`}
                          >
                            {m.won ? 'W' : 'L'}
                          </span>
                        </td>
                        <td className="py-2.5 pr-3 font-medium text-[#17241F]">{m.opponent}</td>
                        <td className="py-2.5 pr-3 text-[#17241F]">{m.tournament}</td>
                        <td className="py-2.5 pr-3 text-[#64736C]">{m.surface}</td>
                        <td className="py-2.5 pr-3 text-[#64736C]">{m.round}</td>
                        <td className="py-2.5 tabular-nums text-[#64736C]">{m.score || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  )
}
