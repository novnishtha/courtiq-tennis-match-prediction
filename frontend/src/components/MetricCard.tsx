export function MetricCard({
  label,
  value,
  sublabel,
  highlight = false,
}: {
  label: string
  value: string | number
  sublabel?: string
  highlight?: boolean
}) {
  return (
    <div
      className={`rounded-xl border p-4 ${
        highlight
          ? 'bg-[#123D32] text-white border-[#123D32]'
          : 'bg-white text-[#17241F] border-[#DFE5DE]'
      }`}
    >
      <div className={`text-xs font-medium uppercase tracking-wider ${highlight ? 'text-[#CBE85A]' : 'text-[#64736C]'}`}>
        {label}
      </div>
      <div className="mt-1.5 text-2xl font-bold font-[Manrope] tabular-nums leading-tight">
        {value}
      </div>
      {sublabel && (
        <div className={`mt-1 text-xs ${highlight ? 'text-white/80' : 'text-[#64736C]'}`}>
          {sublabel}
        </div>
      )}
    </div>
  )
}
