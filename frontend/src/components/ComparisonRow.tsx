interface ComparisonRowProps {
  label: string
  leftValue: string | number
  rightValue: string | number
  leftAdvantage?: boolean
  rightAdvantage?: boolean
}

export function ComparisonRow({
  label,
  leftValue,
  rightValue,
  leftAdvantage = false,
  rightAdvantage = false,
}: ComparisonRowProps) {
  return (
    <div className="grid grid-cols-3 items-center py-2.5 px-3 border-b border-[#F0F3EE] last:border-b-0 text-sm">
      <div
        className={`text-left tabular-nums font-medium ${
          leftAdvantage ? 'text-[#123D32] font-semibold' : 'text-[#17241F]'
        }`}
      >
        {leftValue}
      </div>
      <div className="text-center text-xs font-medium text-[#64736C] px-2">{label}</div>
      <div
        className={`text-right tabular-nums font-medium ${
          rightAdvantage ? 'text-[#123D32] font-semibold' : 'text-[#17241F]'
        }`}
      >
        {rightValue}
      </div>
    </div>
  )
}
