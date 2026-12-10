import { useEffect, useId, useRef, useState } from 'react'
import { Search, X, Check } from 'lucide-react'
import { api } from '../lib/api'
import { formatHand, formatRank } from '../lib/format'
import type { PlayerSummary } from '../types/api'

interface PlayerSelectorProps {
  label: string
  selected: PlayerSummary | null
  onSelect: (player: PlayerSummary | null) => void
  excludePlayerId?: number | null
  placeholder?: string
}

export function PlayerSelector({
  label,
  selected,
  onSelect,
  excludePlayerId,
  placeholder = 'Search ATP player by name or country...',
}: PlayerSelectorProps) {
  const inputId = useId()
  const listId = useId()
  const containerRef = useRef<HTMLDivElement>(null)
  const [query, setQuery] = useState(selected?.player_name ?? '')
  const [results, setResults] = useState<PlayerSummary[]>([])
  const [open, setOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [activeIndex, setActiveIndex] = useState(-1)

  useEffect(() => {
    setQuery(selected?.player_name ?? '')
  }, [selected?.player_id, selected?.player_name])

  useEffect(() => {
    function handleOutside(e: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    document.addEventListener('mousedown', handleOutside)
    return () => document.removeEventListener('mousedown', handleOutside)
  }, [])

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      setLoading(true)
      try {
        const res = await api.searchPlayers(query, 15, 0, controller.signal)
        setResults(res.items)
        setActiveIndex(-1)
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          setResults([])
        }
      } finally {
        setLoading(false)
      }
    }, 180)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [query, open])

  function handleKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (!open) {
      if (e.key === 'ArrowDown' || e.key === 'Enter') {
        setOpen(true)
      }
      return
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setActiveIndex((i) => Math.min(i + 1, results.length - 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setActiveIndex((i) => Math.max(i - 1, 0))
    } else if (e.key === 'Enter' && activeIndex >= 0 && results[activeIndex]) {
      e.preventDefault()
      const candidate = results[activeIndex]
      if (candidate.player_id !== excludePlayerId) {
        onSelect(candidate)
        setOpen(false)
      }
    } else if (e.key === 'Escape') {
      setOpen(false)
    }
  }

  return (
    <div ref={containerRef} className="relative">
      <label htmlFor={inputId} className="block text-xs font-semibold uppercase tracking-wider text-[#64736C] mb-1.5">
        {label}
      </label>
      <div className="relative">
        <Search className="w-4 h-4 text-[#64736C] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" aria-hidden="true" />
        <input
          id={inputId}
          type="text"
          role="combobox"
          aria-expanded={open}
          aria-controls={listId}
          aria-autocomplete="list"
          value={query}
          placeholder={placeholder}
          onFocus={() => setOpen(true)}
          onChange={(e) => {
            setQuery(e.target.value)
            setOpen(true)
            if (selected && e.target.value !== selected.player_name) {
              onSelect(null)
            }
          }}
          onKeyDown={handleKeyDown}
          className="w-full pl-9 pr-9 py-2.5 rounded-lg border border-[#DFE5DE] bg-white text-sm text-[#17241F] placeholder:text-[#8A9791] focus:border-[#123D32]"
        />
        {query && (
          <button
            type="button"
            aria-label={`Clear ${label}`}
            onClick={() => {
              setQuery('')
              onSelect(null)
              setOpen(true)
            }}
            className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 rounded text-[#64736C] hover:text-[#17241F]"
          >
            <X className="w-4 h-4" />
          </button>
        )}
      </div>

      {open && (
        <ul
          id={listId}
          role="listbox"
          className="absolute z-30 mt-1.5 w-full max-h-72 overflow-y-auto rounded-xl border border-[#DFE5DE] bg-white shadow-lg divide-y divide-[#F0F3EE]"
        >
          {loading && (
            <li className="px-3.5 py-3 text-xs text-[#64736C]">Searching players...</li>
          )}
          {!loading && results.length === 0 && (
            <li className="px-3.5 py-3 text-xs text-[#64736C]">No matching players found.</li>
          )}
          {!loading &&
            results.map((p, idx) => {
              const isExcluded = p.player_id === excludePlayerId
              const isSelected = selected?.player_id === p.player_id
              return (
                <li
                  key={p.player_id}
                  role="option"
                  aria-selected={isSelected}
                  aria-disabled={isExcluded}
                  onClick={() => {
                    if (isExcluded) return
                    onSelect(p)
                    setQuery(p.player_name)
                    setOpen(false)
                  }}
                  className={`px-3.5 py-2.5 flex items-center justify-between gap-2 text-sm transition-colors ${
                    isExcluded
                      ? 'opacity-45 cursor-not-allowed bg-[#F7F8F4]'
                      : idx === activeIndex
                      ? 'bg-[#EEF2EC] cursor-pointer'
                      : 'hover:bg-[#F7F8F4] cursor-pointer'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="font-medium text-[#17241F] truncate flex items-center gap-1.5">
                      <span>{p.player_name}</span>
                      {p.ioc && (
                        <span className="text-[11px] font-semibold px-1.5 py-0.5 rounded bg-[#EEF2EC] text-[#123D32]">
                          {p.ioc}
                        </span>
                      )}
                      {isExcluded && (
                        <span className="text-[11px] text-[#9B3B26]">(Already selected)</span>
                      )}
                    </div>
                    <div className="text-xs text-[#64736C] mt-0.5 tabular-nums">
                      Rank {formatRank(p.latest_rank)} • {formatHand(p.hand)} • {p.matches_played} matches
                    </div>
                  </div>
                  {isSelected && <Check className="w-4 h-4 text-[#123D32] shrink-0" aria-hidden="true" />}
                </li>
              )
            })}
        </ul>
      )}
    </div>
  )
}
