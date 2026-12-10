import { useState } from 'react'
import { NavLink, Link } from 'react-router-dom'
import { Menu, X, Activity } from 'lucide-react'

const NAV_ITEMS = [
  { to: '/', label: 'Home' },
  { to: '/predict', label: 'Predict' },
  { to: '/players', label: 'Players' },
  { to: '/h2h', label: 'Head-to-Head' },
  { to: '/insights', label: 'Insights' },
  { to: '/about', label: 'About' },
]

interface LayoutProps {
  children: React.ReactNode
  localMaxDate?: string
}

export function Layout({ children, localMaxDate }: LayoutProps) {
  const [mobileOpen, setMobileOpen] = useState(false)

  return (
    <div className="min-h-screen flex flex-col bg-[#F7F8F4] text-[#17241F]">
      <header className="sticky top-0 z-40 bg-white/95 backdrop-blur-sm border-b border-[#DFE5DE]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <Link
            to="/"
            className="flex items-center gap-2.5 text-[#123D32] font-bold text-lg tracking-tight shrink-0"
          >
            <span className="w-8 h-8 rounded-lg bg-[#123D32] text-[#CBE85A] flex items-center justify-center">
              <Activity className="w-4 h-4" aria-hidden="true" />
            </span>
            <span className="font-[Manrope]">CourtIQ</span>
          </Link>

          <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-1">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) =>
                  `px-3.5 py-2 rounded-lg text-sm font-medium transition-colors ${
                    isActive
                      ? 'bg-[#123D32] text-white'
                      : 'text-[#64736C] hover:text-[#17241F] hover:bg-[#EEF2EC]'
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="hidden md:flex items-center gap-3">
            <Link
              to="/predict"
              className="px-4 py-2 rounded-lg text-sm font-semibold bg-[#CBE85A] text-[#17241F] hover:bg-[#bddd46] transition-colors"
            >
              Predict a Match
            </Link>
          </div>

          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            aria-expanded={mobileOpen}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            className="md:hidden p-2 rounded-lg text-[#17241F] hover:bg-[#EEF2EC]"
          >
            {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>

        {mobileOpen && (
          <nav
            aria-label="Mobile navigation"
            className="md:hidden border-t border-[#DFE5DE] bg-white px-4 py-3 space-y-1"
          >
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `block px-3 py-2.5 rounded-lg text-sm font-medium ${
                    isActive
                      ? 'bg-[#123D32] text-white'
                      : 'text-[#17241F] hover:bg-[#EEF2EC]'
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
        )}
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {children}
      </main>

      <footer className="border-t border-[#DFE5DE] bg-white mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs text-[#64736C]">
          <div>
            <span className="font-semibold text-[#17241F]">CourtIQ</span> — Pre-Match ATP Tennis Intelligence
            {localMaxDate ? ` • Historical archive through ${localMaxDate}` : ''}
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <Link to="/insights" className="hover:text-[#123D32] underline-offset-2 hover:underline">
              Model Benchmarks
            </Link>
            <Link to="/about" className="hover:text-[#123D32] underline-offset-2 hover:underline">
              Methodology &amp; Attribution
            </Link>
          </div>
        </div>
      </footer>
    </div>
  )
}
