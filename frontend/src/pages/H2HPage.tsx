import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'
import { api } from '../lib/api'
import { formatHand, formatPct, formatRank } from '../lib/format'
import type { H2HResponse, PlayerSummary } from '../types/api'
import { PlayerSelector } from '../components/PlayerSelector'
import { ComparisonRow } from '../components/ComparisonRow'
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews'

export function H2HPage() {
  const [p1, setP1] = useState<PlayerSummary | null>(null)
  const [p2, setP2] = useState<PlayerSummary | null>(null)
  const [data, setData] = useState<H2HResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([
      api.searchPlayers('Jannik Sinner', 1, 0, controller.signal),
      api.searchPlayers('Carlos Alcaraz', 1, 0, controller.signal),
    ])
      .then(([r1, r2]) => {
        if (r1.items[0]) setP1(r1.items[0])
        if (r2.items[0]) setP2(r2.items[0])
      })
      .catch(() => {})
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!p1 || !p2 || p1.player_id === p2.player_id) {
      setData(null)
      return
    }
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    api
      .getH2H(p1.player_id, p2.player_id, controller.signal)
      .then(setData)
      .catch((err) => {
        if ((err as Error).name !== 'AbortError') {
          setError((err as Error).message || 'Failed to load head-to-head data.')
        }
      })
      .finally(() => setLoading(false))
    return () => controller.abort()
  }, [p1?.player_id, p2?.player_id])

  const samePlayer = Boolean(p1 && p2 && p1.player_id === p2.player_id)

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#17241F]">Head-to-Head</h1>
          <p className="text-sm text-[#64736C] mt-1">
            Compare historical tour meetings, surface rivalries, and career metrics between any two ATP players.
          </p>
        </div>
        {p1 && p2 && !samePlayer && (
          <Link
            to={`/predict?p1=${encodeURIComponent(p1.player_name)}&p2=${encodeURIComponent(p2.player_name)}`}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#123D32] text-white text-sm font-semibold hover:bg-[#0D2E26] shrink-0"
          >
            Predict this Matchup
            <ArrowRight className="w-4 h-4" aria-hidden="true" />
          </Link>
        )}
      </div>

      <div className="rounded-2xl border border-[#DFE5DE] bg-white p-5 grid grid-cols-1 md:grid-cols-2 gap-4">
        <PlayerSelector label="Player 1" selected={p1} onSelect={setP1} excludePlayerId={p2?.player_id} />
        <PlayerSelector label="Player 2" selected={p2} onSelect={setP2} excludePlayerId={p1?.player_id} />
      </div>

      {samePlayer && (
        <ErrorAlert title="Invalid comparison" message="Please select two different players." />
      )}

      {loading && <LoadingSkeleton rows={4} />}
      {error && <ErrorAlert message={error} />}

      {data && !loading && (
        <div className="space-y-6">
          {/* Overall H2H Scoreboard */}
          <section className="rounded-2xl border border-[#DFE5DE] bg-[#123D32] text-white p-6">
            <div className="text-center text-xs uppercase tracking-wider text-[#CBE85A] font-semibold">
              Historical ATP Head-to-Head ({data.total_meetings} {data.total_meetings === 1 ? 'meeting' : 'meetings'} through {data.local_max_date})
            </div>
            <div className="mt-4 grid grid-cols-3 items-center text-center gap-4">
              <div>
                <div className="text-lg sm:text-xl font-bold truncate">{data.player_1.player_name}</div>
                <div className="text-xs text-white/75 mt-0.5">
                  {formatRank(data.player_1.latest_rank)} • {data.player_1.ioc ?? 'ATP'}
                </div>
              </div>
              <div className="font-[Manrope] text-3xl sm:text-5xl font-extrabold tabular-nums text-[#CBE85A]">
                {data.p1_wins} – {data.p2_wins}
              </div>
              <div>
                <div className="text-lg sm:text-xl font-bold truncate">{data.player_2.player_name}</div>
                <div className="text-xs text-white/75 mt-0.5">
                  {formatRank(data.player_2.latest_rank)} • {data.player_2.ioc ?? 'ATP'}
                </div>
              </div>
            </div>
          </section>

          {data.total_meetings === 0 && (
            <EmptyState
              title="0 previous ATP tour meetings"
              description={`${data.player_1.player_name} and ${data.player_2.player_name} have not met in the 2000–2026 processed ATP singles archive. Career comparison metrics are shown below.`}
            />
          )}

          {/* Surface Breakdown & Metric Comparison */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5 rounded-xl border border-[#DFE5DE] bg-white p-5 space-y-4">
              <h2 className="text-base font-bold text-[#17241F]">H2H by Surface</h2>
              <div className="space-y-4">
                {data.surface_breakdown.map((sb) => {
                  const p1Pct = sb.total > 0 ? (sb.p1_wins / sb.total) * 100 : 50
                  return (
                    <div key={sb.surface} className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-[#17241F]">{sb.surface}</span>
                        <span className="tabular-nums text-[#64736C]">
                          {sb.total === 0
                            ? '0 meetings'
                            : `${data.player_1.player_name.split(' ').slice(-1)[0]} ${sb.p1_wins} – ${sb.p2_wins} ${data.player_2.player_name.split(' ').slice(-1)[0]}`}
                        </span>
                      </div>
                      <div className="h-2.5 w-full rounded-full bg-[#E5EAE4] overflow-hidden flex">
                        {sb.total > 0 && (
                          <>
                            <div style={{ width: `${p1Pct}%` }} className="bg-[#123D32]" />
                            <div style={{ width: `${100 - p1Pct}%` }} className="bg-[#CBE85A]" />
                          </>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            <div className="lg:col-span-7 rounded-xl border border-[#DFE5DE] bg-white p-5">
              <h2 className="text-base font-bold text-[#17241F] mb-3">Career Profile Comparison</h2>
              <div className="grid grid-cols-3 text-xs font-bold text-[#123D32] pb-2 border-b border-[#DFE5DE] px-3">
                <span className="truncate">{data.player_1.player_name}</span>
                <span className="text-center text-[#64736C]">Metric</span>
                <span className="text-right truncate">{data.player_2.player_name}</span>
              </div>
              <ComparisonRow
                label="Latest ATP Rank"
                leftValue={formatRank(data.player_1.latest_rank)}
                rightValue={formatRank(data.player_2.latest_rank)}
                leftAdvantage={(data.player_1.latest_rank ?? 9999) < (data.player_2.latest_rank ?? 9999)}
                rightAdvantage={(data.player_2.latest_rank ?? 9999) < (data.player_1.latest_rank ?? 9999)}
              />
              <ComparisonRow
                label="Dynamic Overall Elo"
                leftValue={data.player_1.dyn_elo_overall?.toFixed(1) ?? 'Unavailable'}
                rightValue={data.player_2.dyn_elo_overall?.toFixed(1) ?? 'Unavailable'}
                leftAdvantage={(data.player_1.dyn_elo_overall ?? 0) > (data.player_2.dyn_elo_overall ?? 0)}
                rightAdvantage={(data.player_2.dyn_elo_overall ?? 0) > (data.player_1.dyn_elo_overall ?? 0)}
              />
              <ComparisonRow
                label="Career Win Rate"
                leftValue={formatPct(data.player_1.win_rate)}
                rightValue={formatPct(data.player_2.win_rate)}
                leftAdvantage={(data.player_1.win_rate ?? 0) > (data.player_2.win_rate ?? 0)}
                rightAdvantage={(data.player_2.win_rate ?? 0) > (data.player_1.win_rate ?? 0)}
              />
              <ComparisonRow
                label="Titles (Grand Slams)"
                leftValue={`${data.player_1.titles_won} (${data.player_1.grand_slam_titles})`}
                rightValue={`${data.player_2.titles_won} (${data.player_2.grand_slam_titles})`}
              />
              <ComparisonRow
                label="Service Points Won"
                leftValue={formatPct(data.player_1.service_pts_won_pct)}
                rightValue={formatPct(data.player_2.service_pts_won_pct)}
              />
              <ComparisonRow
                label="Break Points Saved"
                leftValue={formatPct(data.player_1.bp_saved_pct)}
                rightValue={formatPct(data.player_2.bp_saved_pct)}
              />
              <ComparisonRow
                label="Handedness"
                leftValue={formatHand(data.player_1.hand)}
                rightValue={formatHand(data.player_2.hand)}
              />
            </div>
          </div>

          {/* Past Meetings Table */}
          {data.recent_meetings.length > 0 && (
            <section className="rounded-xl border border-[#DFE5DE] bg-white p-5">
              <h2 className="text-base font-bold text-[#17241F] mb-3">
                Match History ({data.recent_meetings.length} shown)
              </h2>
              <div className="overflow-x-auto">
                <table className="w-full text-xs sm:text-sm text-left">
                  <thead className="text-xs text-[#64736C] border-b border-[#DFE5DE]">
                    <tr>
                      <th className="py-2.5 pr-3 font-medium">Date</th>
                      <th className="py-2.5 pr-3 font-medium">Tournament</th>
                      <th className="py-2.5 pr-3 font-medium">Surface</th>
                      <th className="py-2.5 pr-3 font-medium">Round</th>
                      <th className="py-2.5 pr-3 font-medium">Winner</th>
                      <th className="py-2.5 font-medium">Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F0F3EE]">
                    {data.recent_meetings.map((m, idx) => (
                      <tr key={idx}>
                        <td className="py-2.5 pr-3 tabular-nums text-[#64736C] whitespace-nowrap">{m.date}</td>
                        <td className="py-2.5 pr-3 font-medium text-[#17241F]">{m.tournament}</td>
                        <td className="py-2.5 pr-3 text-[#64736C]">{m.surface}</td>
                        <td className="py-2.5 pr-3 text-[#64736C]">{m.round}</td>
                        <td className="py-2.5 pr-3 font-semibold text-[#123D32]">{m.winner_name}</td>
                        <td className="py-2.5 tabular-nums text-[#64736C]">{m.score || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  )
}
