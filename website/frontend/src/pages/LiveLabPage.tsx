import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import gsap from 'gsap'
import { useGSAP } from '@gsap/react'
import {
  AlertTriangle,
  CheckCircle2,
  RefreshCw,
  Search,
  ShieldAlert,
  Upload,
} from 'lucide-react'
import { DEMO_SAMPLES } from '../data/projectData'
import { OpticalLoupe } from '../components/OpticalLoupe'
import { SlidingTabs } from '../components/SlidingTabs'

gsap.registerPlugin(useGSAP)

interface ClassProb {
  code: string
  name: string
  category: string
  malignant: boolean
  probability: number
}

interface ModelPrediction {
  model: {
    id: string
    code: string
    name: string
    architecture: string
    val_macro_f1: number
    size_mb: number
    mode: 'live' | 'preview'
  }
  mode: 'live' | 'preview'
  predicted_code: string
  predicted_name: string
  predicted_category: string
  is_malignant: boolean
  argmax_code: string
  threshold_triggered: boolean
  confidence: number
  malignant_probability: number
  referral_recommended: boolean
  low_confidence: boolean
  inference_ms: number
  probabilities: ClassProb[]
}

interface PredictResponse {
  image_info: { width: number; height: number; format: string; resized_to: string }
  mel_threshold: number
  results: Record<string, ModelPrediction>
}

type ViewMode = 'all' | 'model_c' | 'model_b' | 'model_a'

const VIEW_TABS = [
  { id: 'all', label: 'Compare All 3' },
  { id: 'model_c', label: 'Model C' },
  { id: 'model_b', label: 'Model B' },
  { id: 'model_a', label: 'Model A' },
] as const

const MALIGNANT_SET = new Set(['akiec', 'bcc', 'mel'])

/** Optimistic client-side melanoma threshold re-application for 0ms slider feedback (UI Tip #2) */
function applyOptimisticThreshold(card: ModelPrediction, t: number): ModelPrediction {
  const mel = card.probabilities.find((p) => p.code === 'mel')
  const top = card.probabilities[0]
  if (!mel || !top) return card
  const triggered = mel.probability >= t && top.code !== 'mel'
  const chosen = mel.probability >= t ? mel : top
  return {
    ...card,
    predicted_code: chosen.code,
    predicted_name: chosen.name,
    predicted_category: chosen.category,
    is_malignant: chosen.malignant,
    argmax_code: top.code,
    threshold_triggered: triggered,
    confidence: chosen.probability,
    referral_recommended: card.malignant_probability >= 0.3 || MALIGNANT_SET.has(chosen.code),
    low_confidence: chosen.probability < 0.5,
  }
}

export function LiveLabPage({ onReloadModels }: { onReloadModels: () => Promise<void> }) {
  const [searchParams] = useSearchParams()
  const labRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string>('')
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null)
  const [viewMode, setViewMode] = useState<ViewMode>('all')
  const [melThreshold, setMelThreshold] = useState<number>(0.2)
  const [loading, setLoading] = useState(false)
  const [reloading, setReloading] = useState(false)
  const [pulseKey, setPulseKey] = useState(0)
  const [toast, setToast] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [rawResponse, setRawResponse] = useState<PredictResponse | null>(null)
  const [dragging, setDragging] = useState(false)

  const showToast = useCallback((msg: string) => {
    setToast(msg)
  }, [])

  useEffect(() => {
    if (!toast) return
    const t = window.setTimeout(() => setToast(null), 2600)
    return () => window.clearTimeout(t)
  }, [toast])

  const runPrediction = useCallback(async (file: File, sampleId: string | null) => {
    setLoading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('model_id', 'all')
      form.append('mel_threshold', '0.20')
      if (sampleId) form.append('sample_id', sampleId)

      const res = await fetch('/api/predict', { method: 'POST', body: form })
      if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`)
      const data: PredictResponse = await res.json()
      setRawResponse(data)
      setPulseKey((k) => k + 1)
    } catch (err) {
      setError(
        err instanceof Error
          ? `Backend unreachable (${err.message}). Start website/start.ps1.`
          : 'Prediction failed.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  const loadSample = useCallback(
    async (sampleId: string) => {
      const sample = DEMO_SAMPLES.find((s) => s.id === sampleId) ?? DEMO_SAMPLES[0]
      setActiveSampleId(sample.id)
      setPreviewUrl(sample.imageUrl)
      const blob = await fetch(sample.imageUrl).then((r) => r.blob())
      const file = new File([blob], `${sample.id}.jpg`, { type: 'image/jpeg' })
      setSelectedFile(file)
      await runPrediction(file, sample.id)
    },
    [runPrediction],
  )

  useEffect(() => {
    const initial = searchParams.get('sample') || DEMO_SAMPLES[0].id
    loadSample(initial)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Optimistic instant cards: filter by viewMode + apply threshold client-side with zero latency
  const cards = useMemo(() => {
    if (!rawResponse) return []
    const order: Array<'model_c' | 'model_b' | 'model_a'> =
      viewMode === 'all' ? ['model_c', 'model_b', 'model_a'] : [viewMode]
    return order
      .map((id) => rawResponse.results[id])
      .filter(Boolean)
      .map((card) => applyOptimisticThreshold(card, melThreshold))
  }, [rawResponse, viewMode, melThreshold])

  // Tip #3: Stagger list rows by 30ms on new prediction or mode switch
  useGSAP(
    () => {
      if (!rawResponse) return
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.fromTo(
          '.prob-bar',
          { scaleX: 0 },
          {
            scaleX: 1,
            transformOrigin: 'left center',
            duration: 0.5,
            stagger: 0.015,
            ease: 'power3.out',
            overwrite: 'auto',
          },
        )
      })
      return () => mm.revert()
    },
    { scope: labRef, dependencies: [rawResponse, viewMode] },
  )

  const handleFile = (file: File) => {
    setActiveSampleId(null)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
    showToast(`Loaded ${file.name}`)
    runPrediction(file, null)
  }

  const handleReload = async () => {
    setReloading(true)
    try {
      const res = await fetch('/api/reload', { method: 'POST' })
      const data = await res.json()
      await onReloadModels()
      const n = data.live_models?.length ?? 0
      showToast(n > 0 ? `${n} live Keras model(s) active` : 'No .keras files found yet — outputs stay simulated')
      if (selectedFile) await runPrediction(selectedFile, activeSampleId)
    } finally {
      setReloading(false)
    }
  }

  const anyPreview = cards.some((c) => c.mode === 'preview')

  return (
    <div ref={labRef} className="bg-studio-ivory relative min-h-screen pt-22 pb-20 text-[#171614]">
      <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />

      <div className="relative z-10 mx-auto max-w-[1320px] px-5 sm:px-8 lg:px-10">
        {/* Header Bar */}
        <div className="flex flex-col justify-between gap-4 pb-6 lg:flex-row lg:items-end">
          <div>
            <h1 className="font-display text-[clamp(2rem,3.2vw,2.85rem)] font-bold tracking-[-0.025em] text-[#171614]">
              Live Diagnostic Lab
            </h1>
            <p className="mt-1.5 text-[15px] text-[#5E5A52]">
              Drop any dermatoscopic lesion to inspect Model C, Model B, and Model A in parallel.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <SlidingTabs options={VIEW_TABS} value={viewMode} onChange={setViewMode} size="sm" />
            <button
              type="button"
              onClick={handleReload}
              disabled={reloading}
              className="press-tactile inline-flex items-center gap-1.5 rounded-full bg-[#FDFCFA] px-4 py-2 text-[13px] font-medium text-[#171614] shadow-[0_4px_14px_-6px_rgba(23,22,20,0.16)] hover:bg-white"
              title="Rescan website/models/ for exported .keras files"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${reloading ? 'animate-spin' : ''}`} />
              Rescan Weights
            </button>
          </div>
        </div>

        {/* Main 12-col Studio Grid */}
        <div className="grid grid-cols-1 gap-7 lg:grid-cols-12">
          {/* Left Optical Inspector */}
          <div className="space-y-5 lg:col-span-4">
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragging(false)
                const dropped = e.dataTransfer.files?.[0]
                if (dropped) handleFile(dropped)
              }}
              className={`rounded-[26px] bg-[#14171F] p-3.5 text-white shadow-[0_24px_60px_-24px_rgba(23,22,20,0.45)] transition-all ${
                dragging ? 'ring-2 ring-[#E85D3F]' : ''
              }`}
            >
              {previewUrl ? (
                <OpticalLoupe
                  src={previewUrl}
                  alt="Uploaded dermatoscopic lesion"
                  className="aspect-[4/3] w-full rounded-[18px] bg-[#0B0C10]"
                >
                  <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-1.5 rounded-full bg-black/55 px-2.5 py-1 text-[11px] font-medium text-white/90 backdrop-blur-md">
                    <Search className="h-3 w-3 text-[#D8B480]" />
                    2.15× Loupe
                  </div>
                </OpticalLoupe>
              ) : (
                <div className="flex aspect-[4/3] items-center justify-center rounded-[18px] bg-[#0B0C10] text-[14px] text-white/55">
                  Drop a dermatoscopic image
                </div>
              )}

              <div className="mt-3.5 flex items-center justify-between gap-2 px-1">
                <div className="text-[12px] text-[#A9A59D] tabular-nums">
                  {rawResponse
                    ? `${rawResponse.image_info.width}×${rawResponse.image_info.height} → 224×224`
                    : 'JPEG or PNG lesion image'}
                </div>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="press-tactile inline-flex items-center gap-1.5 rounded-full bg-[#E85D3F] px-4 py-2 text-[13px] font-semibold text-white hover:bg-[#D95134]"
                >
                  <Upload className="h-3.5 w-3.5" />
                  Upload
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) handleFile(f)
                  }}
                />
              </div>
            </div>

            {/* Sample picker */}
            <div className="rounded-[24px] bg-[#FDFCFA] p-5 shadow-[0_10px_30px_-18px_rgba(23,22,20,0.14)]">
              <div className="font-display text-[14px] font-semibold text-[#171614]">
                Verified HAM10000 Cases
              </div>
              <div className="mt-3 space-y-2.5">
                {DEMO_SAMPLES.map((s) => {
                  const active = activeSampleId === s.id
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => loadSample(s.id)}
                      className={`press-tactile flex w-full items-center gap-3 rounded-2xl p-2.5 text-left transition-colors ${
                        active ? 'bg-[#171614] text-[#FDFCFA]' : 'bg-[#F3EFE8] text-[#171614] hover:bg-[#EAE4D9]'
                      }`}
                    >
                      <img
                        src={s.imageUrl}
                        alt={s.title}
                        className="h-12 w-12 shrink-0 rounded-xl object-cover"
                      />
                      <div className="min-w-0">
                        <div className="truncate text-[14px] font-semibold">{s.title}</div>
                        <div className={`truncate text-[12px] ${active ? 'text-white/70' : 'text-[#5E5A52]'}`}>
                          {s.subtitle}
                        </div>
                      </div>
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Optimistic Threshold Control */}
            <div className="rounded-[24px] bg-[#FDFCFA] p-5 shadow-[0_10px_30px_-18px_rgba(23,22,20,0.14)]">
              <div className="flex items-baseline justify-between">
                <label htmlFor="lab-thresh" className="font-display text-[14px] font-semibold text-[#171614]">
                  Melanoma Safety Threshold
                </label>
                <span className="tabular-nums font-display text-[17px] font-bold text-[#E85D3F]">
                  t = {melThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="lab-thresh"
                type="range"
                min={0.05}
                max={0.5}
                step={0.05}
                value={melThreshold}
                onChange={(e) => setMelThreshold(Number(e.target.value))}
                className="optical-slider mt-4 w-full"
              />
              <div className="mt-2 flex justify-between text-[11px] text-[#5E5A52] tabular-nums">
                <span>0.05 sensitive</span>
                <span>0.20 chosen</span>
                <span>0.50 argmax</span>
              </div>
            </div>
          </div>

          {/* Right Multi-Model Comparison */}
          <div className="space-y-5 lg:col-span-8">
            {error && (
              <div className="rounded-2xl bg-[#E85D3F]/12 p-4 text-[14px] font-medium text-[#C9462B]">
                {error}
              </div>
            )}

            {anyPreview && !error && (
              <div className="rounded-2xl bg-[#EBE6DD] px-4 py-3 text-[13px] text-[#5E5A52]">
                <strong className="text-[#171614]">Simulated output, not a model prediction.</strong> Drop exported{' '}
                <code className="rounded bg-black/[0.06] px-1.5 py-0.5 text-[12px] text-[#171614]">
                  final_model.keras
                </code>{' '}
                files into{' '}
                <code className="rounded bg-black/[0.06] px-1.5 py-0.5 text-[12px] text-[#171614]">
                  website/models/model_&#123;a,b,c&#125;/
                </code>{' '}
                and click <strong>Rescan Weights</strong> to activate live Keras inference.
              </div>
            )}

            {/* Skeleton loader (UI Tip #1) while loading */}
            {loading && cards.length === 0 ? (
              <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
                {[0, 1, 2].map((i) => (
                  <div key={i} className="h-[460px] rounded-[26px] bg-[#FDFCFA] p-5">
                    <div className="skeleton-shimmer h-5 w-28 rounded-lg" />
                    <div className="skeleton-shimmer mt-4 h-24 w-full rounded-2xl" />
                    <div className="mt-5 space-y-3">
                      {[0, 1, 2, 3, 4].map((j) => (
                        <div key={j} className="skeleton-shimmer h-3 w-full rounded-full" />
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div
                className={`grid grid-cols-1 gap-5 ${
                  cards.length > 1 ? 'xl:grid-cols-3' : 'grid-cols-1'
                }`}
              >
                {cards.map((card) => {
                  const isFinalist = card.model.id === 'model_c'
                  return (
                    <article
                      key={`${card.model.id}-${pulseKey}`}
                      className={`flex flex-col justify-between rounded-[26px] p-5 transition-shadow ${
                        isFinalist
                          ? 'pulse-confirm bg-[#14171F] text-[#FDFCFA] shadow-[0_24px_60px_-24px_rgba(20,23,31,0.55)]'
                          : 'bg-[#FDFCFA] text-[#171614] shadow-[0_12px_32px_-20px_rgba(23,22,20,0.16)]'
                      }`}
                    >
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div
                              className={`text-[12px] font-medium ${
                                isFinalist ? 'text-[#D8B480]' : 'text-[#5E5A52]'
                              }`}
                            >
                              {card.model.code} · Val F1 {card.model.val_macro_f1.toFixed(3)}
                            </div>
                            <h2 className="mt-0.5 truncate font-display text-[17px] font-bold">
                              {card.model.name}
                            </h2>
                          </div>
                          <span
                            className={`shrink-0 text-[11px] font-semibold ${
                              card.mode === 'live'
                                ? 'text-[#0E9F8B]'
                                : isFinalist
                                  ? 'text-white/55'
                                  : 'text-[#8A8479]'
                            }`}
                          >
                            {card.mode === 'live' ? 'Live' : 'Simulated'}
                          </span>
                        </div>

                        {/* Top Prediction Block */}
                        <div
                          className={`mt-4 rounded-[18px] p-4 ${
                            isFinalist ? 'bg-white/[0.06]' : 'bg-[#F3EFE8]'
                          }`}
                        >
                          <div className="flex items-baseline justify-between gap-2">
                            <div className="min-w-0">
                              <div
                                className={`text-[12px] ${
                                  isFinalist ? 'text-white/60' : 'text-[#5E5A52]'
                                }`}
                              >
                                {card.predicted_category}
                              </div>
                              <div className="truncate font-display text-[22px] font-bold">
                                {card.predicted_code}
                              </div>
                              <div
                                className={`truncate text-[13px] ${
                                  isFinalist ? 'text-white/75' : 'text-[#5E5A52]'
                                }`}
                              >
                                {card.predicted_name}
                              </div>
                            </div>
                            <div className="tabular-nums font-display text-[24px] font-bold">
                              {(card.confidence * 100).toFixed(1)}%
                            </div>
                          </div>

                          {card.threshold_triggered && (
                            <div className="mt-2 text-[12px] font-semibold text-[#E85D3F]">
                              Threshold override (argmax: {card.argmax_code})
                            </div>
                          )}
                        </div>

                        {/* Referral Callout */}
                        <div
                          className={`mt-3 flex items-center justify-between gap-2 rounded-[14px] px-3.5 py-2.5 text-[12px] ${
                            card.referral_recommended
                              ? isFinalist
                                ? 'bg-[#E85D3F]/20 text-[#FF886B]'
                                : 'bg-[#E85D3F]/12 text-[#C9462B]'
                              : isFinalist
                                ? 'bg-[#0E9F8B]/20 text-[#5EEAD4]'
                                : 'bg-[#0E9F8B]/12 text-[#0A7D6D]'
                          }`}
                        >
                          <span className="flex items-center gap-1.5 whitespace-nowrap font-semibold">
                            {card.referral_recommended ? (
                              <ShieldAlert className="h-4 w-4 shrink-0" />
                            ) : (
                              <CheckCircle2 className="h-4 w-4 shrink-0" />
                            )}
                            {card.referral_recommended ? 'Refer specialist' : 'Lower risk'}
                          </span>
                          <span className="whitespace-nowrap tabular-nums font-bold">
                            {(card.malignant_probability * 100).toFixed(1)}% malig.
                          </span>
                        </div>

                        {card.low_confidence && (
                          <div className="mt-2.5 flex items-center gap-1.5 text-[12px] text-[#D8B480]">
                            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                            Low confidence (&lt;50%)
                          </div>
                        )}

                        {/* 7-class Probability Distribution */}
                        <div className="mt-5 space-y-2.5">
                          {card.probabilities.map((p) => (
                            <div key={p.code}>
                              <div className="flex items-center justify-between text-[12px]">
                                <span className="font-semibold">
                                  {p.code}
                                  {cards.length === 1 && (
                                    <span
                                      className={`ml-2 font-normal ${
                                        isFinalist ? 'text-white/60' : 'text-[#5E5A52]'
                                      }`}
                                    >
                                      {p.name}
                                    </span>
                                  )}
                                </span>
                                <span
                                  className={`tabular-nums ${
                                    isFinalist ? 'text-white/70' : 'text-[#5E5A52]'
                                  }`}
                                >
                                  {(p.probability * 100).toFixed(1)}%
                                </span>
                              </div>
                              <div
                                className={`mt-1 h-1.5 w-full overflow-hidden rounded-full ${
                                  isFinalist ? 'bg-white/10' : 'bg-[#EAE4D9]'
                                }`}
                              >
                                <div
                                  className="prob-bar gpu-anim h-full rounded-full"
                                  style={{
                                    width: `${Math.max(1.5, p.probability * 100)}%`,
                                    backgroundColor: p.malignant
                                      ? '#E85D3F'
                                      : isFinalist
                                        ? '#0E9F8B'
                                        : '#171614',
                                  }}
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div
                        className={`mt-5 flex items-center justify-between pt-3 text-[12px] tabular-nums ${
                          isFinalist ? 'text-white/50' : 'text-[#8A8479]'
                        }`}
                      >
                        <span>{card.inference_ms.toFixed(1)} ms</span>
                        <span>{card.model.size_mb} MB</span>
                      </div>
                    </article>
                  )
                })}
              </div>
            )}

            {activeSampleId && (
              <div className="rounded-[20px] bg-[#EBE6DD] p-4 text-[13px] leading-relaxed text-[#5E5A52]">
                <strong className="text-[#171614]">Case Context: </strong>
                {DEMO_SAMPLES.find((s) => s.id === activeSampleId)?.note}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Toast notification (UI Tip #5) */}
      {toast && (
        <div className="fixed right-5 bottom-5 z-50 rounded-full bg-[#171614] px-5 py-2.5 text-[13px] font-medium text-[#FDFCFA] shadow-[0_14px_38px_rgba(0,0,0,0.35)]">
          {toast}
        </div>
      )}
    </div>
  )
}
