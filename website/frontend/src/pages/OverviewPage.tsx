import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import { useGSAP } from '@gsap/react'
import { ArrowRight, Search } from 'lucide-react'
import { DEMO_SAMPLES, THRESHOLD_CURVE } from '../data/projectData'
import { OpticalLoupe } from '../components/OpticalLoupe'
import { SlidingTabs } from '../components/SlidingTabs'

gsap.registerPlugin(ScrollTrigger, useGSAP)

const PROGRESSION = [
  { label: 'Majority Baseline', note: 'Always predicts nv', f1: 0.115, acc: '67.0%', color: '#BDB7AC' },
  { label: 'Model A · Custom CNN', note: '258k params from scratch', f1: 0.262, acc: '46.3%', color: '#9D978C' },
  { label: 'Logistic Regression', note: 'Linear baseline on 64 px', f1: 0.319, acc: '63.7%', color: '#8A8479' },
  { label: 'MLP Baseline', note: '128 units on 64 px', f1: 0.391, acc: '70.6%', color: '#6E6960' },
  { label: 'Model B · Frozen ResNet-50', note: '263k trainable head', f1: 0.584, acc: '70.7%', color: '#0E9F8B' },
  { label: 'Model C · Fine-Tuned ResNet-50', note: '3-seed finalist (batch 64)', f1: 0.610, acc: '76.5%', color: '#E85D3F' },
]

const SAMPLE_TABS = [
  { id: '0', label: 'Confirmed Melanoma' },
  { id: '1', label: 'Known Failure Case' },
] as const

const MELANOMA_DOTS = Array.from({ length: 167 }, (_, i) => i)

export function OverviewPage() {
  const pageRef = useRef<HTMLDivElement>(null)
  const stageImgRef = useRef<HTMLDivElement>(null)
  const glowRef = useRef<HTMLDivElement>(null)
  const [sampleTab, setSampleTab] = useState<'0' | '1'>('0')
  const [thresholdIdx, setThresholdIdx] = useState(3) // t = 0.20

  const activeSample = DEMO_SAMPLES[Number(sampleTab)]
  const activeThreshold = THRESHOLD_CURVE[thresholdIdx]
  const caughtCount = Math.round(activeThreshold.melRecall * 167)
  const missedCount = 167 - caughtCount

  const handleSampleChange = (next: '0' | '1') => {
    setSampleTab(next)
    // Tip #18: Crossfade + subtle blur when switching visual states
    if (stageImgRef.current) {
      gsap.fromTo(
        stageImgRef.current,
        { autoAlpha: 0.55, filter: 'blur(5px)', scale: 0.985 },
        { autoAlpha: 1, filter: 'blur(0px)', scale: 1, duration: 0.38, ease: 'power2.out', overwrite: 'auto' },
      )
    }
  }

  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        // Tip #1 + #17: Masked clipPath entrance + ease-out
        const heroTl = gsap.timeline({ defaults: { ease: 'power3.out' } })
        heroTl
          .from('.hero-mask', {
            y: 36,
            clipPath: 'inset(0% 0% 100% 0%)',
            autoAlpha: 0,
            duration: 0.85,
            stagger: 0.09,
          })
          .from(
            '.hero-optical',
            { y: 28, scale: 0.96, autoAlpha: 0, duration: 0.9 },
            '-=0.55',
          )

        // Subtle topographic contour parallax on scroll
        gsap.to('.contour-bg', {
          yPercent: 16,
          ease: 'none',
          scrollTrigger: {
            trigger: '.hero-section',
            start: 'top top',
            end: 'bottom top',
            scrub: 0.8,
          },
        })

        // Tip #3: Stagger list rows by 30ms + compositor-only scaleX
        gsap.from('.prog-row', {
          y: 20,
          autoAlpha: 0,
          duration: 0.55,
          stagger: 0.03,
          ease: 'power2.out',
          scrollTrigger: {
            trigger: '.progression-list',
            start: 'top 78%',
            once: true,
          },
        })

        gsap.from('.prog-bar', {
          scaleX: 0,
          transformOrigin: 'left center',
          duration: 0.85,
          stagger: 0.05,
          ease: 'power3.out',
          scrollTrigger: {
            trigger: '.progression-list',
            start: 'top 78%',
            once: true,
          },
        })

        // Section reveals
        gsap.utils.toArray<HTMLElement>('.story-reveal').forEach((el) => {
          gsap.from(el, {
            y: 24,
            autoAlpha: 0,
            duration: 0.55,
            ease: 'power3.out',
            scrollTrigger: {
              trigger: el,
              start: 'top 88%',
              once: true,
            },
          })
        })
      })

      // Ambient mouse-following optical warmth behind hero (quickTo)
      const xGlow = glowRef.current
        ? gsap.quickTo(glowRef.current, 'x', { duration: 0.9, ease: 'power3.out' })
        : null
      const yGlow = glowRef.current
        ? gsap.quickTo(glowRef.current, 'y', { duration: 0.9, ease: 'power3.out' })
        : null

      const onMove = (e: MouseEvent) => {
        if (!xGlow || !yGlow) return
        xGlow((e.clientX / window.innerWidth - 0.5) * 90)
        yGlow((e.clientY / window.innerHeight - 0.5) * 60)
      }
      window.addEventListener('mousemove', onMove, { passive: true })

      return () => {
        window.removeEventListener('mousemove', onMove)
        mm.revert()
      }
    },
    { scope: pageRef },
  )

  return (
    <div ref={pageRef}>
      {/* ACT 1: DEEP OPTICAL DARK HERO (Speckled graphite + Contour lines + Fluted Glass + Live Loupe) */}
      <section className="hero-section bg-graphite-grain relative flex min-h-[100svh] items-center overflow-hidden pt-20 pb-12 text-[#FDFCFA] lg:pt-24 lg:pb-16">
        <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />

        {/* Subtle topographic dermatoglyphic contour lines */}
        <svg
          className="contour-bg pointer-events-none absolute inset-0 z-0 h-full w-full opacity-[0.09]"
          viewBox="0 0 1440 900"
          fill="none"
          preserveAspectRatio="xMidYMid slice"
          aria-hidden="true"
        >
          <path d="M-80 220 C 260 120, 480 420, 820 260 C 1100 130, 1280 280, 1520 190" stroke="#D8B480" strokeWidth="1.2" />
          <path d="M-80 310 C 280 200, 510 510, 860 340 C 1130 210, 1300 370, 1520 280" stroke="#D8B480" strokeWidth="1" />
          <path d="M-80 420 C 310 310, 540 600, 900 430 C 1160 300, 1320 460, 1520 380" stroke="#E85D3F" strokeWidth="0.9" />
          <path d="M-80 540 C 340 430, 580 690, 950 540 C 1190 420, 1340 560, 1520 490" stroke="#0E9F8B" strokeWidth="0.9" />
          <path d="M-80 670 C 360 570, 610 780, 990 660 C 1220 560, 1370 680, 1520 620" stroke="#D8B480" strokeWidth="0.8" />
        </svg>

        {/* Mouse-reactive warm dermatoscope glow */}
        <div
          ref={glowRef}
          aria-hidden="true"
          className="gpu-anim pointer-events-none absolute top-[18%] right-[12%] z-0 h-[420px] w-[420px] rounded-full bg-[#E85D3F]/[0.14] blur-[110px]"
        />

        <div className="relative z-10 mx-auto grid w-full max-w-[1220px] grid-cols-1 items-center gap-10 px-5 sm:px-8 lg:grid-cols-12 lg:gap-12 lg:px-10">
          {/* Left Copy */}
          <div className="lg:col-span-6">
            <h1 className="hero-mask gpu-anim font-display text-[clamp(2.5rem,4.7vw,4.35rem)] font-bold leading-[1.03] tracking-[-0.025em] text-[#FDFCFA]">
              See what <span className="text-[#E85D3F]">67% accuracy</span> hides
            </h1>

            <p className="hero-mask gpu-anim mt-5 max-w-[500px] text-[clamp(1rem,1.25vw,1.16rem)] leading-[1.6] text-[#B8B4AC]">
              Seven dermatoscopic classes across 10,015 HAM10000 images. Lesion-grouped splits,
              hand-verified ResNet-50 transfer learning, and calibrated melanoma triage built for
              honest clinical second opinions.
            </p>

            <div className="hero-mask gpu-anim mt-8 flex flex-wrap items-center gap-3.5">
              <Link
                to="/lab"
                className="press-tactile inline-flex items-center gap-2.5 rounded-full bg-[#E85D3F] px-7 py-3.5 text-[15px] font-semibold text-white shadow-[0_14px_34px_-10px_rgba(232,93,63,0.65)] hover:bg-[#D95134]"
              >
                Open Live Lab
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to="/models"
                className="press-tactile inline-flex items-center gap-2 rounded-full bg-white/[0.08] px-6 py-3.5 text-[15px] font-medium text-[#FDFCFA] backdrop-blur-md hover:bg-white/[0.14]"
              >
                Inspect Architectures
              </Link>
            </div>

            <div className="hero-mask gpu-anim mt-10 grid max-w-[490px] grid-cols-3 gap-6 pt-2">
              <div>
                <div className="tabular-nums font-display text-[clamp(1.5rem,2.3vw,2rem)] font-bold text-[#FDFCFA]">
                  0.610
                </div>
                <div className="mt-1 text-[12px] text-[#8E8B84]">Model C Macro-F1</div>
              </div>
              <div>
                <div className="tabular-nums font-display text-[clamp(1.5rem,2.3vw,2rem)] font-bold text-[#E85D3F]">
                  85.0%
                </div>
                <div className="mt-1 text-[12px] text-[#8E8B84]">Melanoma Recall</div>
              </div>
              <div>
                <div className="tabular-nums font-display text-[clamp(1.5rem,2.3vw,2rem)] font-bold text-[#0E9F8B]">
                  24.2 MB
                </div>
                <div className="mt-1 text-[12px] text-[#8E8B84]">INT8 Quantized</div>
              </div>
            </div>
          </div>

          {/* Right: Fluted Glass Optical Dermatoscope Stage with REAL Magnifier Loupe */}
          <div className="hero-optical gpu-anim lg:col-span-6">
            <div className="fluted-glass relative rounded-[30px] p-3.5 shadow-[0_32px_90px_-24px_rgba(0,0,0,0.75)] ring-1 ring-white/[0.12] sm:p-4">
              <div ref={stageImgRef} className="gpu-anim">
                <OpticalLoupe
                  src={activeSample.imageUrl}
                  alt={activeSample.title}
                  className="aspect-[16/10] w-full rounded-[22px] bg-[#14161D]"
                >
                  {/* Floating hover hint */}
                  <div className="pointer-events-none absolute top-3.5 left-3.5 flex items-center gap-1.5 rounded-full bg-black/55 px-3 py-1 text-[11px] font-medium text-white/90 backdrop-blur-md">
                    <Search className="h-3 w-3 text-[#D8B480]" />
                    Hover to inspect with 2.15× optical loupe
                  </div>

                  {/* Live telemetry bar */}
                  <div className="pointer-events-none absolute inset-x-3 bottom-3 flex items-center justify-between rounded-[18px] bg-[#0B0C10]/78 px-4 py-3 text-white backdrop-blur-xl">
                    <div>
                      <div className="text-[14px] font-semibold text-[#FDFCFA]">{activeSample.title}</div>
                      <div className="text-[12px] text-[#B8B4AC]">{activeSample.subtitle}</div>
                    </div>
                    <div className="text-right tabular-nums">
                      <div className="text-[15px] font-bold text-[#E85D3F]">
                        {sampleTab === '0' ? '93.8% mel' : '99.8% malignant'}
                      </div>
                      <div className="text-[11px] text-[#B8B4AC]">Model B · Gradio demo · 18.3 ms T4</div>
                    </div>
                  </div>
                </OpticalLoupe>
              </div>

              <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3 px-1">
                <SlidingTabs
                  options={SAMPLE_TABS}
                  value={sampleTab}
                  onChange={handleSampleChange}
                  theme="dark"
                  size="sm"
                />
                <Link
                  to={`/lab?sample=${activeSample.id}`}
                  className="text-[13px] font-medium text-[#D8B480] transition-colors hover:text-white"
                >
                  Compare all 3 models →
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ACT 2: WARM STUDIO IVORY — MODEL PROGRESSION & LEAK-FREE DISCIPLINE */}
      <section className="bg-studio-ivory relative py-20 text-[#171614] lg:py-28">
        <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />
        <div className="relative z-10 mx-auto max-w-[1220px] px-5 sm:px-8 lg:px-10">
          <div className="grid grid-cols-1 gap-12 lg:grid-cols-12">
            <div className="story-reveal lg:col-span-5">
              <h2 className="font-display text-[clamp(2rem,3.4vw,3.1rem)] font-bold leading-[1.06] tracking-[-0.025em] text-[#171614]">
                Transfer learning more than doubles Macro-F1
              </h2>
              <p className="mt-5 text-[16px] leading-[1.65] text-[#5E5A52]">
                Because benign moles make up 67% of HAM10000, a majority predictor scores 67%
                accuracy while missing every cancer. A scratch CNN stalls at 0.262. Frozen
                ImageNet ResNet-50 leaps to 0.584, and fine-tuning the final residual block reaches
                0.610 ± 0.004 across three seeds.
              </p>

              {/* Tonal callout block — zero border clutter */}
              <div className="mt-8 rounded-[24px] bg-[#EBE6DD] p-6">
                <div className="text-[13px] font-medium text-[#5E5A52]">Zero Lesion Leakage</div>
                <div className="mt-1.5 font-display text-[20px] font-bold text-[#171614]">
                  10,015 images grouped across 7,470 unique lesions
                </div>
                <div className="mt-5 grid grid-cols-3 gap-4 tabular-nums">
                  <div>
                    <div className="font-display text-[24px] font-bold text-[#171614]">7,011</div>
                    <div className="text-[12px] text-[#5E5A52]">Train (70%)</div>
                  </div>
                  <div>
                    <div className="font-display text-[24px] font-bold text-[#171614]">1,502</div>
                    <div className="text-[12px] text-[#5E5A52]">Validation</div>
                  </div>
                  <div>
                    <div className="font-display text-[24px] font-bold text-[#0E9F8B]">1,502</div>
                    <div className="text-[12px] text-[#5E5A52]">Held-out test</div>
                  </div>
                </div>
              </div>
            </div>

            <div className="progression-list space-y-3.5 lg:col-span-7">
              {PROGRESSION.map((item) => (
                <div
                  key={item.label}
                  className="prog-row gpu-anim rounded-[22px] bg-[#FDFCFA] p-5 shadow-[0_8px_28px_-18px_rgba(23,22,20,0.16)]"
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <div>
                      <span className="font-display text-[16px] font-semibold text-[#171614]">
                        {item.label}
                      </span>
                      <span className="ml-2.5 text-[13px] text-[#5E5A52]">{item.note}</span>
                    </div>
                    <div className="flex items-baseline gap-4 tabular-nums">
                      <span className="text-[12px] text-[#5E5A52]">Acc {item.acc}</span>
                      <span className="font-display text-[18px] font-bold text-[#171614]">
                        {item.f1.toFixed(3)}
                      </span>
                    </div>
                  </div>
                  <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-[#EDE8DF]">
                    <div
                      className="prog-bar gpu-anim h-full rounded-full"
                      style={{
                        width: `${Math.round((item.f1 / 0.66) * 100)}%`,
                        backgroundColor: item.color,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ACT 3: DEEP OBSIDIAN — LIVE 167-MELANOMA CLINICAL TRIAGE MATRIX */}
      <section className="story-reveal bg-graphite-grain relative py-20 text-[#FDFCFA] lg:py-28">
        <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />
        <div className="relative z-10 mx-auto max-w-[1220px] px-5 sm:px-8 lg:px-10">
          <div className="grid grid-cols-1 items-center gap-12 lg:grid-cols-12">
            <div className="lg:col-span-5">
              <h2 className="font-display text-[clamp(2rem,3.4vw,3.1rem)] font-bold leading-[1.06] tracking-[-0.025em]">
                Every lit dot is a caught melanoma
              </h2>
              <p className="mt-4 text-[16px] leading-[1.65] text-[#A9A59D]">
                Standard argmax misses 64 of the 167 validation melanomas. Drag the clinical
                decision threshold calibrated on validation and watch detection jump to 142 of 167
                at <span className="font-semibold text-[#FDFCFA]">t = 0.20</span> — cutting missed
                melanomas by 61%.
              </p>

              <div className="mt-8 rounded-[24px] bg-[#14171F] p-6">
                <div className="flex items-baseline justify-between">
                  <span className="text-[13px] text-[#A9A59D]">Melanoma Threshold</span>
                  <span className="tabular-nums font-display text-[28px] font-bold text-[#E85D3F]">
                    t = {activeThreshold.t.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={THRESHOLD_CURVE.length - 1}
                  step={1}
                  value={thresholdIdx}
                  onChange={(e) => setThresholdIdx(Number(e.target.value))}
                  className="optical-slider mt-4 w-full"
                  aria-label="Melanoma safety threshold"
                />
                <div className="mt-2.5 flex justify-between text-[12px] text-[#8E8B84] tabular-nums">
                  <span>0.05 (sensitive)</span>
                  <span>0.20 (validation rule)</span>
                  <span>0.50 (argmax)</span>
                </div>

                <div className="mt-6 grid grid-cols-3 gap-4 tabular-nums">
                  <div>
                    <div className="font-display text-[22px] font-bold text-[#E85D3F]">
                      {(activeThreshold.melRecall * 100).toFixed(1)}%
                    </div>
                    <div className="text-[11px] text-[#8E8B84]">Mel Recall</div>
                  </div>
                  <div>
                    <div className="font-display text-[22px] font-bold text-[#0E9F8B]">
                      {(activeThreshold.malignantRecall * 100).toFixed(1)}%
                    </div>
                    <div className="text-[11px] text-[#8E8B84]">Malignant</div>
                  </div>
                  <div>
                    <div className="font-display text-[22px] font-bold text-[#FDFCFA]">
                      {activeThreshold.macroF1.toFixed(3)}
                    </div>
                    <div className="text-[11px] text-[#8E8B84]">Macro-F1</div>
                  </div>
                </div>
              </div>
            </div>

            {/* 167-dot live melanoma grid */}
            <div className="lg:col-span-7">
              <div className="rounded-[28px] bg-[#12151C] p-6 shadow-[0_24px_70px_-20px_rgba(0,0,0,0.7)] sm:p-8">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div className="font-display text-[17px] font-semibold text-[#FDFCFA]">
                    167 Validation Melanomas
                  </div>
                  <div className="flex items-center gap-5 text-[13px] tabular-nums">
                    <span className="flex items-center gap-2 text-[#E85D3F]">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#E85D3F]" />
                      {caughtCount} caught
                    </span>
                    <span className="flex items-center gap-2 text-[#8E8B84]">
                      <span className="h-2.5 w-2.5 rounded-full bg-white/15" />
                      {missedCount} missed
                    </span>
                  </div>
                </div>

                <div className="mt-6 grid grid-cols-12 gap-2 sm:grid-cols-[repeat(17,minmax(0,1fr))] sm:gap-2.5">
                  {MELANOMA_DOTS.map((idx) => {
                    const caught = idx < caughtCount
                    return (
                      <span
                        key={idx}
                        className={`aspect-square rounded-full transition-all duration-300 ${
                          caught
                            ? 'scale-100 bg-[#E85D3F] shadow-[0_0_12px_rgba(232,93,63,0.45)]'
                            : 'scale-90 bg-white/[0.11]'
                        }`}
                      />
                    )
                  })}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ACT 4: STUDIO IVORY — EDGE COMPRESSION & CALL TO ACTION */}
      <section className="story-reveal bg-studio-ivory relative py-20 text-[#171614] lg:py-28">
        <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />
        <div className="relative z-10 mx-auto max-w-[1220px] px-5 sm:px-8 lg:px-10">
          <div className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12">
            {/* Nested proportional size sculpture */}
            <div className="lg:col-span-6">
              <div className="rounded-[28px] bg-[#171614] p-7 text-[#FDFCFA] shadow-[0_24px_60px_-24px_rgba(23,22,20,0.45)]">
                <div className="flex items-baseline justify-between">
                  <span className="text-[13px] text-[#A9A59D]">Keras Float32</span>
                  <span className="tabular-nums font-display text-[15px] font-semibold">96.1 MB · 0.574 F1</span>
                </div>

                <div className="mt-4 rounded-[22px] bg-[#252421] p-5">
                  <div className="flex items-baseline justify-between">
                    <span className="text-[13px] text-[#D8B480]">TFLite Float16</span>
                    <span className="tabular-nums font-display text-[15px] font-semibold text-[#D8B480]">
                      47.6 MB · 99.9% match
                    </span>
                  </div>

                  <div className="mt-4 rounded-[18px] bg-[#0E9F8B] p-5 text-[#090A0D]">
                    <div className="flex items-baseline justify-between">
                      <span className="text-[13px] font-semibold">TFLite Dynamic INT8</span>
                      <span className="tabular-nums font-display text-[20px] font-bold">24.2 MB</span>
                    </div>
                    <div className="mt-1 text-[13px] font-medium opacity-85">
                      4× smaller on disk · 0.574 Macro-F1 (no drop) · 100 ms per image on CPU
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div className="lg:col-span-6">
              <h2 className="font-display text-[clamp(2rem,3.3vw,3rem)] font-bold leading-[1.06] tracking-[-0.025em] text-[#171614]">
                Test all three neural networks side by side
              </h2>
              <p className="mt-4 text-[16px] leading-[1.65] text-[#5E5A52]">
                Upload any dermatoscopic photo — or inspect our confirmed melanoma and known
                failure case — across Custom CNN, Frozen ResNet-50, and Fine-Tuned ResNet-50 with
                live magnification and threshold control.
              </p>
              <div className="mt-8 flex flex-wrap gap-3.5">
                <Link
                  to="/lab"
                  className="press-tactile inline-flex items-center gap-2.5 rounded-full bg-[#171614] px-7 py-3.5 text-[15px] font-semibold text-[#FDFCFA] hover:bg-black"
                >
                  Enter Live Diagnostic Lab
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <Link
                  to="/evaluation"
                  className="press-tactile inline-flex items-center gap-2 rounded-full bg-[#EBE6DD] px-6 py-3.5 text-[15px] font-medium text-[#171614] hover:bg-[#E1DACD]"
                >
                  Inspect Confusion Matrix
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}
