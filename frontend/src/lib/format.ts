export function formatPct(value: number | null | undefined, decimals = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable'
  return `${value.toFixed(decimals)}%`
}

export function formatNumber(value: number | null | undefined, decimals = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'Unavailable'
  return value.toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
}

export function formatRank(rank: number | null | undefined): string {
  if (rank === null || rank === undefined || Number.isNaN(rank)) return 'Unranked'
  return `#${Math.round(rank)}`
}

export function formatHand(hand: string | null | undefined): string {
  if (hand === 'R') return 'Right-handed'
  if (hand === 'L') return 'Left-handed'
  if (hand === 'A') return 'Ambidextrous'
  return 'Unknown'
}

export const TOURNEY_LEVEL_LABELS: Record<string, string> = {
  G: 'Grand Slam',
  M: 'Masters 1000',
  A: 'ATP 250 / 500',
  F: 'Tour Finals',
}

export const ROUND_LABELS: Record<string, string> = {
  F: 'Final',
  SF: 'Semifinal',
  QF: 'Quarterfinal',
  R16: 'Round of 16',
  R32: 'Round of 32',
  R64: 'Round of 64',
  R128: 'Round of 128',
  RR: 'Round Robin',
  BR: 'Bronze Match',
  ER: 'Early Round',
}

export const SURFACE_COLORS: Record<string, { badge: string; bar: string; text: string }> = {
  Hard: {
    badge: 'bg-[#E8F0F5] text-[#1D4B66] border-[#C5D8E4]',
    bar: '#245B7A',
    text: 'text-[#245B7A]',
  },
  Clay: {
    badge: 'bg-[#F6EBE6] text-[#8D3F21] border-[#E6C9BC]',
    bar: '#B85C38',
    text: 'text-[#B85C38]',
  },
  Grass: {
    badge: 'bg-[#E8F3EC] text-[#1D543A] border-[#C1DEC9]',
    bar: '#2A6F4E',
    text: 'text-[#2A6F4E]',
  },
}
