import { useMemo, useState } from 'react'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { Copy, Check, Printer, Sparkles, Info } from 'lucide-react'
import { ErrorAlert, LoadingSkeleton } from './StateViews'

interface ReportRendererProps {
  markdown: string | null
  backendUsed: string | null
  llmError: string | null
  loading: boolean
  error: string | null
  onRetry: () => void
}

export function ReportRenderer({
  markdown,
  backendUsed,
  llmError,
  loading,
  error,
  onRetry,
}: ReportRendererProps) {
  const [copied, setCopied] = useState(false)

  const sanitizedHtml = useMemo(() => {
    if (!markdown) return ''
    const raw = marked.parse(markdown, { async: false }) as string
    return DOMPurify.sanitize(raw)
  }, [markdown])

  async function handleCopy() {
    if (!markdown) return
    try {
      await navigator.clipboard.writeText(markdown)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      // clipboard unavailable
    }
  }

  return (
    <section
      aria-label="AI Analytical Report"
      className="rounded-xl border border-[#DFE5DE] bg-white p-6 print-only-full"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[#F0F3EE]">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-[#EEF2EC] text-[#123D32] flex items-center justify-center">
            <Sparkles className="w-4 h-4" aria-hidden="true" />
          </div>
          <div>
            <h3 className="text-base font-bold text-[#17241F]">AI Scouting Report</h3>
            <p className="text-xs text-[#64736C]">
              Grounded in the ML match brief
              {backendUsed ? ` • Generated via ${backendUsed.replace('_', ' ')}` : ''}
            </p>
          </div>
        </div>

        {markdown && !loading && (
          <div className="flex items-center gap-2 no-print">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#DFE5DE] text-xs font-medium text-[#17241F] hover:bg-[#F7F8F4]"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-[#123D32]" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy'}
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#DFE5DE] text-xs font-medium text-[#17241F] hover:bg-[#F7F8F4]"
            >
              <Printer className="w-3.5 h-3.5" />
              Print
            </button>
          </div>
        )}
      </div>

      {llmError && (
        <div className="mt-4 rounded-lg bg-[#FBF6E8] border border-[#EAD9A7] px-3.5 py-2.5 text-xs text-[#6B5313]">
          External LLM provider unavailable ({llmError}). Showing deterministic grounded scouting template.
        </div>
      )}

      <div className="mt-4">
        {loading && <LoadingSkeleton rows={4} />}
        {!loading && error && (
          <ErrorAlert
            title="Report generation failed"
            message={`${error} The ML prediction above remains valid.`}
            onRetry={onRetry}
          />
        )}
        {!loading && !error && sanitizedHtml && (
          <div
            className="prose prose-sm max-w-none text-[#17241F]
              [&_h3]:text-base [&_h3]:font-bold [&_h3]:text-[#123D32] [&_h3]:mt-5 [&_h3]:mb-2
              [&_p]:leading-relaxed [&_p]:text-[#17241F] [&_p]:mb-3
              [&_ul]:list-disc [&_ul]:pl-5 [&_ul]:space-y-1.5 [&_li]:text-[#17241F]
              [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:rounded [&_code]:bg-[#F1F4EF] [&_code]:text-xs"
            dangerouslySetInnerHTML={{ __html: sanitizedHtml }}
          />
        )}
      </div>

      <div className="mt-5 pt-3 border-t border-[#F0F3EE] flex items-start gap-2 text-xs text-[#64736C]">
        <Info className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
        <span>
          This narrative is an AI-generated interpretation of the pre-match statistical brief and TreeSHAP drivers.
          It does not independently predict the match outcome or access live court conditions.
        </span>
      </div>
    </section>
  )
}
