import { Database, ShieldCheck, Cpu, Sparkles, AlertCircle } from 'lucide-react'

export function AboutPage() {
  return (
    <div className="max-w-4xl space-y-8">
      <div>
        <h1 className="text-2xl sm:text-3xl font-extrabold text-[#17241F]">About CourtIQ</h1>
        <p className="text-sm text-[#64736C] mt-1">
          Architecture, pre-match modeling methodology, limitations, and dataset attribution.
        </p>
      </div>

      {/* Architecture */}
      <section className="rounded-2xl border border-[#DFE5DE] bg-white p-6 space-y-4">
        <h2 className="text-lg font-bold text-[#17241F]">System Architecture (No RAG)</h2>
        <p className="text-sm text-[#64736C] leading-relaxed">
          CourtIQ separates deterministic machine learning inference from natural-language interpretation.
          There is no retrieval-augmented generation (RAG) or vector database; every AI scouting report is
          generated strictly from the structured JSON match brief produced by the v3 inference engine.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 pt-2">
          {[
            { icon: Database, title: '1. ATP Archive', desc: 'Cleaned singles matches (2000–2026) on Hard, Clay, Grass.' },
            { icon: ShieldCheck, title: '2. Pre-Match Features', desc: '26 leak-free differentials + Dynamic-K/Decay Elo.' },
            { icon: Cpu, title: '3. v3 ML Ensemble', desc: 'XGBoost primary + Logistic Regression & Random Forest.' },
            { icon: Sparkles, title: '4. Grounded Report', desc: 'TreeSHAP attributions + LLM / template commentary.' },
          ].map((s) => (
            <div key={s.title} className="rounded-xl bg-[#F7F8F4] border border-[#E6ECE4] p-4">
              <s.icon className="w-4 h-4 text-[#123D32] mb-2" aria-hidden="true" />
              <div className="text-xs font-bold text-[#17241F]">{s.title}</div>
              <div className="text-xs text-[#64736C] mt-1 leading-relaxed">{s.desc}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Pre-Match Integrity */}
      <section className="rounded-2xl border border-[#DFE5DE] bg-white p-6 space-y-3">
        <h2 className="text-lg font-bold text-[#17241F]">Pre-Match Data Integrity</h2>
        <ul className="list-disc pl-5 space-y-2 text-sm text-[#17241F]">
          <li>
            <strong>Chronological feature computation:</strong> Rolling form (last 5, 10, 20 matches),
            rolling serve/return percentages (15-match window), head-to-head counts, and Dynamic Elo ratings
            are computed strictly from matches occurring prior to the target match.
          </li>
          <li>
            <strong>Inactivity decay:</strong> If a player has been inactive for more than 60 days prior to the
            reference date, their Dynamic Elo decays exponentially toward the 1500 baseline.
          </li>
          <li>
            <strong>Scope &amp; exclusions:</strong> The cleaned dataset covers ATP tour-level singles on
            Hard, Clay, and Grass across Grand Slams (G), Masters 1000 (M), ATP 250/500 (A), and Tour Finals (F).
            Davis Cup (D), Olympics (O), and Carpet matches are excluded.
          </li>
        </ul>
      </section>

      {/* Limitations */}
      <section className="rounded-2xl border border-[#DFE5DE] bg-[#FBF6E8] p-6 space-y-2">
        <div className="flex items-center gap-2 text-[#6B5313] font-bold text-base">
          <AlertCircle className="w-4 h-4" aria-hidden="true" />
          <h2>Known Limitations</h2>
        </div>
        <ul className="list-disc pl-5 space-y-1.5 text-sm text-[#5C4810]">
          <li>Historical archive data ends on 2026-05-25 unless optional live tennis API updates are enabled server-side.</li>
          <li>2026 is a partial season and should not be compared directly to full-year totals.</li>
          <li>Pre-match models cannot observe late injuries, weather shifts, or intra-match tactical adjustments.</li>
        </ul>
      </section>

      {/* Attribution */}
      <section className="rounded-2xl border border-[#DFE5DE] bg-white p-6 space-y-2">
        <h2 className="text-lg font-bold text-[#17241F]">Dataset Attribution</h2>
        <p className="text-sm text-[#64736C] leading-relaxed">
          Historical ATP match, player, and ranking CSVs are sourced from the{' '}
          <a
            href="https://github.com/Aneeshers/tennis-sackmann-archive"
            target="_blank"
            rel="noreferrer"
            className="text-[#123D32] font-medium underline underline-offset-2"
          >
            tennis-sackmann-archive
          </a>{' '}
          (Jeff Sackmann ATP dataset mirror).
        </p>
      </section>
    </div>
  )
}
