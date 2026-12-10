import { Award } from 'lucide-react'

interface ProbabilityBarProps {
  p1Name: string
  p2Name: string
  xgbP1Prob: number
  lrP1Prob: number
  rfP1Prob: number
  predictedWinner: string
}

export function ProbabilityBar({
  p1Name,
  p2Name,
  xgbP1Prob,
  lrP1Prob,
  rfP1Prob,
  predictedWinner,
}: ProbabilityBarProps) {
  const p1Pct = Math.round(xgbP1Prob * 1000) / 10
  const p2Pct = Math.round((1 - xgbP1Prob) * 1000) / 10
  const p1Favored = predictedWinner === p1Name

  return (
    <div className="rounded-xl border border-[#DFE5DE] bg-white p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <span className="text-xs font-semibold uppercase tracking-wider text-[#64736C]">
          Estimated Win Probability (XGBoost v3)
        </span>
        <span className="text-xs text-[#64736C]">
          Pre-match model estimate, not a guaranteed outcome
        </span>
      </div>

      <div className="flex items-baseline justify-between gap-4 mb-2">
        <div className="flex items-center gap-2 min-w-0">
          {p1Favored && <Award className="w-4 h-4 text-[#123D32] shrink-0" aria-label="Predicted winner" />}
          <span className={`font-semibold truncate ${p1Favored ? 'text-[#123D32]' : 'text-[#17241F]'}`}>
            {p1Name}
          </span>
          <span className="font-[Manrope] font-bold text-lg tabular-nums text-[#123D32]">
            {p1Pct.toFixed(1)}%
          </span>
        </div>

        <div className="flex items-center gap-2 min-w-0 text-right">
          <span className="font-[Manrope] font-bold text-lg tabular-nums text-[#4E5E57]">
            {p2Pct.toFixed(1)}%
          </span>
          <span className={`font-semibold truncate ${!p1Favored ? 'text-[#123D32]' : 'text-[#17241F]'}`}>
            {p2Name}
          </span>
          {!p1Favored && <Award className="w-4 h-4 text-[#123D32] shrink-0" aria-label="Predicted winner" />}
        </div>
      </div>

      <div
        className="h-3.5 w-full rounded-full overflow-hidden bg-[#E5EAE4] flex"
        role="img"
        aria-label={`${p1Name} ${p1Pct.toFixed(1)}% versus ${p2Name} ${p2Pct.toFixed(1)}%`}
      >
        <div
          style={{ width: `${p1Pct}%` }}
          className="h-full bg-[#123D32] transition-all duration-300"
        />
        <div
          style={{ width: `${p2Pct}%` }}
          className="h-full bg-[#CBE85A] transition-all duration-300"
        />
      </div>

      <div className="mt-4 pt-3 border-t border-[#F0F3EE] grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs">
        <div className="flex items-center justify-between sm:block px-2.5 py-1.5 rounded-lg bg-[#F7F8F4]">
          <span className="text-[#64736C]">XGBoost (Primary)</span>
          <div className="font-semibold text-[#17241F] tabular-nums sm:mt-0.5">
            {p1Name.split(' ').slice(-1)[0]} {(xgbP1Prob * 100).toFixed(1)}%
          </div>
        </div>
        <div className="flex items-center justify-between sm:block px-2.5 py-1.5 rounded-lg bg-[#F7F8F4]">
          <span className="text-[#64736C]">Logistic Regression</span>
          <div className="font-semibold text-[#17241F] tabular-nums sm:mt-0.5">
            {p1Name.split(' ').slice(-1)[0]} {(lrP1Prob * 100).toFixed(1)}%
          </div>
        </div>
        <div className="flex items-center justify-between sm:block px-2.5 py-1.5 rounded-lg bg-[#F7F8F4]">
          <span className="text-[#64736C]">Random Forest</span>
          <div className="font-semibold text-[#17241F] tabular-nums sm:mt-0.5">
            {p1Name.split(' ').slice(-1)[0]} {(rfP1Prob * 100).toFixed(1)}%
          </div>
        </div>
      </div>
    </div>
  )
}
