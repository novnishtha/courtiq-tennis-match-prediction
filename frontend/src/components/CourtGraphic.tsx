export function CourtGraphic() {
  return (
    <div className="relative rounded-2xl bg-[#123D32] p-6 sm:p-8 overflow-hidden border border-[#0E3128]">
      <svg
        viewBox="0 0 480 300"
        className="w-full h-auto"
        role="img"
        aria-label="Abstract geometric tennis court diagram with baseline and service box lines"
      >
        {/* Outer court surface */}
        <rect x="20" y="20" width="440" height="260" rx="6" fill="#164A3D" stroke="#DFE5DE" strokeOpacity="0.35" strokeWidth="2" />
        {/* Doubles sidelines */}
        <line x1="20" y1="52" x2="460" y2="52" stroke="#DFE5DE" strokeOpacity="0.3" strokeWidth="1.5" />
        <line x1="20" y1="248" x2="460" y2="248" stroke="#DFE5DE" strokeOpacity="0.3" strokeWidth="1.5" />
        {/* Service lines */}
        <line x1="130" y1="52" x2="130" y2="248" stroke="#DFE5DE" strokeOpacity="0.35" strokeWidth="1.5" />
        <line x1="350" y1="52" x2="350" y2="248" stroke="#DFE5DE" strokeOpacity="0.35" strokeWidth="1.5" />
        {/* Center service line */}
        <line x1="130" y1="150" x2="350" y2="150" stroke="#DFE5DE" strokeOpacity="0.35" strokeWidth="1.5" />
        {/* Net line */}
        <line x1="240" y1="12" x2="240" y2="288" stroke="#CBE85A" strokeWidth="2.5" strokeDasharray="5 4" />
        {/* Center mark */}
        <line x1="20" y1="150" x2="30" y2="150" stroke="#DFE5DE" strokeOpacity="0.6" strokeWidth="2" />
        <line x1="450" y1="150" x2="460" y2="150" stroke="#DFE5DE" strokeOpacity="0.6" strokeWidth="2" />

        {/* Analytical trajectory / Elo arc */}
        <path
          d="M 55 215 Q 240 65 420 105"
          fill="none"
          stroke="#CBE85A"
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <circle cx="55" cy="215" r="5" fill="#CBE85A" />
        <circle cx="240" cy="123" r="4" fill="#FFFFFF" />
        <circle cx="420" cy="105" r="6" fill="#CBE85A" />

        {/* Subtle telemetry labels */}
        <text x="42" y="236" fill="#CBE85A" fontSize="10" fontFamily="Inter, sans-serif" fontWeight="600">
          PRE-MATCH FEATURES
        </text>
        <text x="330" y="92" fill="#FFFFFF" fontSize="10" fontFamily="Inter, sans-serif" fontWeight="600">
          WIN PROBABILITY
        </text>
      </svg>
    </div>
  )
}
