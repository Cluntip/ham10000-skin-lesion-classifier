import { useEffect, useState } from 'react'
import { CheckCircle2, Clock } from 'lucide-react'
import { CLASS_ORDER, COMPRESSION_FALLBACK, VALIDATION_LEADERBOARD } from '../data/projectData'

interface MetricsPayload {
  validation: {
    confusion_matrices: Record<string, number[][]>
    auc: Record<string, Record<string, number>>
  } | null
  compression: Array<{
    mode: string
    size_mb: number
    macro_f1: number
    accuracy: number
    same_prediction: number
    cpu: { mean_ms: number }
  }> | null
  test_ready: boolean
}

const MATRIX_OPTIONS = [
  { id: 'resnet50_finetune', label: 'Model C (Fine-Tuned)' },
  { id: 'resnet50_finetune_mel0.2', label: 'Model C (t = 0.20)' },
  { id: 'resnet50_frozen', label: 'Model B (Frozen)' },
  { id: 'custom_cnn', label: 'Model A (Custom CNN)' },
  { id: 'mlp_baseline', label: 'MLP Baseline' },
  { id: 'logreg_baseline', label: 'LogReg Baseline' },
  { id: 'majority_baseline', label: 'Majority Baseline' },
]

export function EvaluationPage() {
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null)
  const [matrixModel, setMatrixModel] = useState('resnet50_finetune')
  const [hovered, setHovered] = useState<{
    r: number
    c: number
    trueCls: string
    predCls: string
    count: number
    share: number
  } | null>(null)

  useEffect(() => {
    fetch('/api/metrics')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) setMetrics(data)
      })
      .catch(() => {})
  }, [])

  const matrix = metrics?.validation?.confusion_matrices?.[matrixModel]
  const aucMap = metrics?.validation?.auc?.[matrixModel]
  const compressionRows = metrics?.compression
    ? [
        { mode: 'Keras (.keras)', size_mb: 96.06, macro_f1: 0.5743, accuracy: 0.6957, same_prediction: 1.0, cpu_ms: 92.7 },
        ...metrics.compression.map((c) => ({
          mode: `TFLite ${c.mode}`,
          size_mb: c.size_mb,
          macro_f1: c.macro_f1,
          accuracy: c.accuracy,
          same_prediction: c.same_prediction,
          cpu_ms: c.cpu.mean_ms,
        })),
      ]
    : COMPRESSION_FALLBACK

  return (
    <div className="bg-studio-ivory relative min-h-screen pt-22 pb-24 text-[#171614]">
      <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />

      <div className="relative z-10 mx-auto max-w-[1220px] px-5 sm:px-8 lg:px-10">
        <div className="flex flex-col justify-between gap-4 pb-8 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <h1 className="font-display text-[clamp(2rem,3.4vw,3.1rem)] font-bold leading-[1.06] tracking-[-0.025em] text-[#171614]">
              Evaluation &amp; Error Analysis
            </h1>
            <p className="mt-2.5 text-[15px] text-[#5E5A52]">
              Every selection and threshold rule runs strictly on validation (1,502 images). The
              held-out test split remains sealed for the single final evaluation.
            </p>
          </div>
          <div
            className={`inline-flex items-center gap-2 self-start rounded-full px-4 py-2 text-[13px] font-semibold ${
              metrics?.test_ready
                ? 'bg-[#0E9F8B]/15 text-[#0A7D6D]'
                : 'bg-[#EBE6DD] text-[#5E5A52]'
            }`}
          >
            {metrics?.test_ready ? (
              <>
                <CheckCircle2 className="h-4 w-4" />
                Held-out test results loaded
              </>
            ) : (
              <>
                <Clock className="h-4 w-4" />
                Test split sealed (pending final lock)
              </>
            )}
          </div>
        </div>

        {/* Thermal Interactive 7x7 Confusion Matrix */}
        <section className="grid grid-cols-1 gap-7 lg:grid-cols-12">
          <div className="rounded-[28px] bg-[#14171F] p-6 text-[#FDFCFA] shadow-[0_24px_60px_-24px_rgba(20,23,31,0.55)] sm:p-8 lg:col-span-8">
            <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
              <div>
                <h2 className="font-display text-[21px] font-bold">
                  Thermal 7×7 Confusion Matrix
                </h2>
                <p className="mt-1 text-[13px] text-[#A9A59D]">
                  Teal diagonal = true recall · Coral off-diagonal = clinical confusions
                </p>
              </div>
              <select
                value={matrixModel}
                onChange={(e) => setMatrixModel(e.target.value)}
                className="rounded-full bg-white/10 px-4 py-2 text-[13px] font-medium text-[#FDFCFA] outline-none ring-1 ring-white/15 focus:ring-[#E85D3F]"
                aria-label="Choose model confusion matrix"
              >
                {MATRIX_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id} className="bg-[#14171F] text-white">
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            {matrix ? (
              <div className="mt-6 overflow-x-auto">
                <table className="w-full min-w-[500px] border-separate border-spacing-1.5 text-center tabular-nums text-[12px]">
                  <thead>
                    <tr>
                      <th className="p-1 text-left text-[11px] font-medium text-[#8E8B84]">
                        True \ Pred
                      </th>
                      {CLASS_ORDER.map((c, idx) => (
                        <th
                          key={c}
                          className={`p-1 font-semibold transition-colors ${
                            hovered?.c === idx ? 'text-[#E85D3F]' : 'text-[#FDFCFA]'
                          }`}
                        >
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {matrix.map((row, rIdx) => {
                      const rowTotal = row.reduce((a, b) => a + b, 0) || 1
                      return (
                        <tr key={CLASS_ORDER[rIdx]}>
                          <th
                            className={`p-1 text-left font-semibold transition-colors ${
                              hovered?.r === rIdx ? 'text-[#0E9F8B]' : 'text-[#FDFCFA]'
                            }`}
                          >
                            {CLASS_ORDER[rIdx]}
                            <span className="ml-1 text-[10px] font-normal text-[#8E8B84]">
                              ({rowTotal})
                            </span>
                          </th>
                          {row.map((val, cIdx) => {
                            const share = val / rowTotal
                            const isDiag = rIdx === cIdx
                            const bg = isDiag
                              ? `rgba(14, 159, 139, ${Math.max(0.14, share * 0.92)})`
                              : val > 0
                                ? `rgba(232, 93, 63, ${Math.min(0.85, Math.max(0.12, share * 1.8))})`
                                : 'rgba(255,255,255,0.04)'
                            const activeCross =
                              hovered && (hovered.r === rIdx || hovered.c === cIdx)
                            return (
                              <td
                                key={CLASS_ORDER[cIdx]}
                                onMouseEnter={() =>
                                  setHovered({
                                    r: rIdx,
                                    c: cIdx,
                                    trueCls: CLASS_ORDER[rIdx],
                                    predCls: CLASS_ORDER[cIdx],
                                    count: val,
                                    share,
                                  })
                                }
                                onMouseLeave={() => setHovered(null)}
                                style={{ backgroundColor: bg }}
                                className={`cursor-default rounded-xl py-2.5 font-semibold text-white transition-all duration-150 ${
                                  hovered?.r === rIdx && hovered?.c === cIdx
                                    ? 'scale-105 ring-2 ring-white'
                                    : activeCross
                                      ? 'opacity-100'
                                      : hovered
                                        ? 'opacity-55'
                                        : 'opacity-100'
                                }`}
                              >
                                {val}
                              </td>
                            )
                          })}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="mt-6 rounded-2xl bg-white/[0.06] p-6 text-[14px] text-[#A9A59D]">
                Start the backend server to load confusion matrices from validation_m3c.json.
              </div>
            )}

            <div className="mt-5 rounded-2xl bg-white/[0.06] px-4 py-3 text-[13px] text-[#B8B4AC]">
              {hovered ? (
                <span>
                  True <strong className="text-white">{hovered.trueCls}</strong> → Predicted{' '}
                  <strong className="text-white">{hovered.predCls}</strong>:{' '}
                  <strong className="tabular-nums text-[#D8B480]">{hovered.count}</strong> images (
                  {(hovered.share * 100).toFixed(1)}% of true {hovered.trueCls})
                </span>
              ) : (
                'Hover any cell to cross-highlight its row & column and inspect exact counts.'
              )}
            </div>
          </div>

          <div className="space-y-6 lg:col-span-4">
            <div className="rounded-[28px] bg-[#FDFCFA] p-6 shadow-[0_14px_38px_-22px_rgba(23,22,20,0.16)]">
              <h3 className="font-display text-[18px] font-bold text-[#171614]">
                One-vs-Rest ROC AUC
              </h3>
              <p className="mt-1 text-[13px] text-[#5E5A52]">
                Threshold-independent ranking quality ({matrixModel})
              </p>
              <div className="mt-4 space-y-3 tabular-nums">
                {CLASS_ORDER.map((cls) => {
                  const val = aucMap?.[cls] ?? 0
                  return (
                    <div key={cls} className="flex items-center justify-between text-[13px]">
                      <span className="font-semibold text-[#171614]">{cls}</span>
                      <div className="mx-3 h-2 flex-1 overflow-hidden rounded-full bg-[#EDE8DF]">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.round(val * 100)}%`,
                            backgroundColor: cls === 'mel' ? '#E85D3F' : '#0E9F8B',
                          }}
                        />
                      </div>
                      <span className="w-12 text-right font-bold text-[#171614]">
                        {val ? val.toFixed(3) : '—'}
                      </span>
                    </div>
                  )
                })}
              </div>
            </div>

            <div className="rounded-[28px] bg-[#EBE6DD] p-6 text-[#171614]">
              <h3 className="font-display text-[18px] font-bold">
                Most Common Confusion &amp; Fix
              </h3>
              <p className="mt-2 text-[13px] leading-relaxed text-[#5E5A52]">
                <strong className="text-[#171614]">nv → mel</strong> (180 in Model B, 154 in Model
                C) is caused by inverse-frequency class weights. Turning weights off drops false
                alarms to 20 — but halves melanoma recall to 34.7% and loses <code className="text-[#171614]">df</code> completely.
              </p>
              <p className="mt-3 text-[13px] leading-relaxed text-[#5E5A52]">
                Tempering class-weight power to <strong className="text-[#E85D3F]">0.5</strong> plus
                validation threshold <strong className="text-[#0E9F8B]">t = 0.20</strong> balances
                both clinical costs.
              </p>
            </div>
          </div>
        </section>

        {/* Leaderboard + TFLite Compression */}
        <section className="mt-10 grid grid-cols-1 gap-7 lg:grid-cols-12">
          <div className="rounded-[28px] bg-[#FDFCFA] p-6 shadow-[0_14px_38px_-22px_rgba(23,22,20,0.16)] sm:p-8 lg:col-span-7">
            <h2 className="font-display text-[20px] font-bold text-[#171614]">
              Validation Leaderboard
            </h2>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[520px] border-collapse text-left text-[13px] tabular-nums">
                <thead>
                  <tr className="text-[#8A8479]">
                    <th className="py-2.5 font-medium">Model</th>
                    <th className="py-2.5 text-right font-medium">Macro-F1</th>
                    <th className="py-2.5 text-right font-medium">Mel Recall</th>
                    <th className="py-2.5 text-right font-medium">Accuracy</th>
                  </tr>
                </thead>
                <tbody>
                  {VALIDATION_LEADERBOARD.map((row) => (
                    <tr
                      key={row.id}
                      className={
                        row.id === 'model_c_final'
                          ? 'bg-[#E85D3F]/[0.1] font-semibold'
                          : 'odd:bg-[#F6F3EE]/60'
                      }
                    >
                      <td className="rounded-l-xl px-2.5 py-2.5 text-[#171614]">{row.label}</td>
                      <td className="py-2.5 text-right font-bold text-[#171614]">
                        {row.macroF1.toFixed(3)}
                      </td>
                      <td className="py-2.5 text-right font-semibold text-[#E85D3F]">
                        {(row.melRecall * 100).toFixed(1)}%
                      </td>
                      <td className="rounded-r-xl px-2.5 py-2.5 text-right text-[#5E5A52]">
                        {(row.accuracy * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-[28px] bg-[#FDFCFA] p-6 shadow-[0_14px_38px_-22px_rgba(23,22,20,0.16)] sm:p-8 lg:col-span-5">
            <h2 className="font-display text-[20px] font-bold text-[#171614]">
              TFLite Edge Compression
            </h2>
            <div className="mt-4 space-y-3 tabular-nums">
              {compressionRows.map((r) => {
                const isInt8 = r.mode.includes('int8')
                return (
                  <div
                    key={r.mode}
                    className={`flex items-center justify-between rounded-2xl p-4 ${
                      isInt8 ? 'bg-[#14171F] text-[#FDFCFA]' : 'bg-[#F3EFE8] text-[#171614]'
                    }`}
                  >
                    <div>
                      <div className="font-display text-[14px] font-bold">{r.mode}</div>
                      <div className={`text-[12px] ${isInt8 ? 'text-white/65' : 'text-[#5E5A52]'}`}>
                        F1 {r.macro_f1.toFixed(4)} · {(r.same_prediction * 100).toFixed(1)}% match
                      </div>
                    </div>
                    <div className="text-right">
                      <div
                        className={`font-display text-[18px] font-bold ${
                          isInt8 ? 'text-[#0E9F8B]' : 'text-[#171614]'
                        }`}
                      >
                        {r.size_mb.toFixed(1)} MB
                      </div>
                      <div className={`text-[11px] ${isInt8 ? 'text-white/60' : 'text-[#5E5A52]'}`}>
                        {r.cpu_ms.toFixed(0)} ms CPU
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}
