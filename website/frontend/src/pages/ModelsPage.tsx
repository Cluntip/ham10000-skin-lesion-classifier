import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import gsap from 'gsap'
import { useGSAP } from '@gsap/react'
import { ArrowRight, Lock, Unlock, Zap } from 'lucide-react'
import {
  FINALIST_SEEDS,
  HEAD_WIDTH_STUDY,
  MODEL_ARCHITECTURES,
  MODEL_C_SWEEP,
} from '../data/projectData'
import { SlidingTabs } from '../components/SlidingTabs'

gsap.registerPlugin(useGSAP)

type ModelKey = 'model_a' | 'model_b' | 'model_c'

const MODEL_TABS = [
  { id: 'model_a', label: 'Model A · Custom CNN' },
  { id: 'model_b', label: 'Model B · Frozen ResNet-50' },
  { id: 'model_c', label: 'Model C · Fine-Tuned' },
] as const

export function ModelsPage() {
  const [selected, setSelected] = useState<ModelKey>('model_c')
  const pageRef = useRef<HTMLDivElement>(null)
  const arch = MODEL_ARCHITECTURES[selected]

  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        // Tip #3 (30ms stagger) + Tip #18 (subtle blur crossfade)
        gsap.fromTo(
          '.layer-row',
          { y: 14, autoAlpha: 0, filter: 'blur(3px)' },
          {
            y: 0,
            autoAlpha: 1,
            filter: 'blur(0px)',
            duration: 0.42,
            stagger: 0.03,
            ease: 'power2.out',
            overwrite: 'auto',
          },
        )
      })
      return () => mm.revert()
    },
    { scope: pageRef, dependencies: [selected] },
  )

  return (
    <div ref={pageRef} className="bg-studio-ivory relative min-h-screen pt-22 pb-24 text-[#171614]">
      <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />

      <div className="relative z-10 mx-auto max-w-[1220px] px-5 sm:px-8 lg:px-10">
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <h1 className="font-display text-[clamp(2rem,3.4vw,3.1rem)] font-bold leading-[1.06] tracking-[-0.025em] text-[#171614]">
              Three architectures verified down to the last parameter
            </h1>
            <p className="mt-3 text-[16px] leading-relaxed text-[#5E5A52]">
              Every layer shape and parameter count is derived by hand and asserted against Keras
              in unit tests. Switch models to see what stays frozen and what adapts to HAM10000.
            </p>
          </div>

          <SlidingTabs options={MODEL_TABS} value={selected} onChange={setSelected} size="sm" />
        </div>

        {/* Selected Blueprint */}
        <section className="mt-10 grid grid-cols-1 gap-7 lg:grid-cols-12">
          <div className="rounded-[28px] bg-[#14171F] p-7 text-[#FDFCFA] shadow-[0_24px_60px_-24px_rgba(20,23,31,0.55)] lg:col-span-4">
            <div className="text-[13px] font-semibold text-[#D8B480]">{arch.code}</div>
            <h2 className="mt-1 font-display text-[26px] font-bold tracking-[-0.02em]">
              {arch.title}
            </h2>
            <p className="mt-3 text-[14px] leading-relaxed text-[#A9A59D]">{arch.summary}</p>

            <dl className="mt-7 space-y-3.5 text-[14px]">
              <div className="flex justify-between gap-4">
                <dt className="text-[#8E8B84]">Total parameters</dt>
                <dd className="tabular-nums font-semibold text-[#FDFCFA]">{arch.totalParams}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[#8E8B84]">Trainable</dt>
                <dd className="tabular-nums font-semibold text-[#E85D3F]">{arch.trainableParams}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[#8E8B84]">Validation Macro-F1</dt>
                <dd className="tabular-nums font-semibold text-[#0E9F8B]">{arch.valMacroF1}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[#8E8B84]">Melanoma recall</dt>
                <dd className="tabular-nums font-semibold text-[#FDFCFA]">{arch.valMelRecall}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt className="text-[#8E8B84]">T4 runtime</dt>
                <dd className="tabular-nums text-[#D8B480]">{arch.bestRunTime}</dd>
              </div>
            </dl>

            <div className="mt-6 rounded-2xl bg-white/[0.06] p-4 text-[12px] leading-relaxed text-[#A9A59D]">
              <strong className="text-[#FDFCFA]">Ownership: </strong>
              {arch.owner}
            </div>

            <Link
              to="/lab"
              className="press-tactile mt-6 inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#E85D3F] px-5 py-3 text-[14px] font-semibold text-white hover:bg-[#D95134]"
            >
              Test {arch.code} in Live Lab
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>

          <div className="rounded-[28px] bg-[#FDFCFA] p-6 shadow-[0_14px_38px_-22px_rgba(23,22,20,0.16)] sm:p-8 lg:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h3 className="font-display text-[19px] font-bold text-[#171614]">
                Layer-by-Layer Tensor Flow
              </h3>
              <div className="flex items-center gap-5 text-[12px] text-[#5E5A52]">
                <span className="inline-flex items-center gap-1.5 font-medium text-[#E85D3F]">
                  <Unlock className="h-3.5 w-3.5" /> Trainable
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <Lock className="h-3.5 w-3.5 text-[#8A8479]" /> Frozen / Structural
                </span>
              </div>
            </div>

            <div className="mt-5 space-y-2.5">
              {arch.layers.map((layer) => (
                <div
                  key={layer.name}
                  className={`layer-row gpu-anim rounded-[18px] p-4 ${
                    layer.trainable
                      ? 'bg-[#E85D3F]/[0.08]'
                      : 'bg-[#F3EFE8]'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      {layer.trainable ? (
                        <Unlock className="h-4 w-4 shrink-0 text-[#E85D3F]" />
                      ) : (
                        <Lock className="h-4 w-4 shrink-0 text-[#8A8479]" />
                      )}
                      <span className="font-display text-[15px] font-semibold text-[#171614]">
                        {layer.name}
                      </span>
                    </div>
                    <div className="flex items-center gap-4 tabular-nums text-[13px]">
                      <span className="rounded-lg bg-white/75 px-2.5 py-0.5 font-medium text-[#171614]">
                        {layer.output}
                      </span>
                      <span className="w-28 text-right font-bold text-[#171614]">
                        {layer.params}
                      </span>
                    </div>
                  </div>
                  <p className="mt-1.5 pl-6 text-[13px] text-[#5E5A52]">{layer.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Model C Sweep + Architecture Factor + 3-Seed Decision */}
        <section className="mt-14 grid grid-cols-1 gap-7 lg:grid-cols-12">
          <div className="flex flex-col gap-7 lg:col-span-8">
            <div className="rounded-[28px] bg-[#FDFCFA] p-6 shadow-[0_14px_38px_-22px_rgba(23,22,20,0.16)] sm:p-8">
              <h2 className="font-display text-[22px] font-bold text-[#171614]">
                Model C Controlled Validation Sweep
              </h2>
              <p className="mt-1.5 text-[14px] text-[#5E5A52]">
                One factor changed per phase on seed 42: learning rate, class-weight power, dropout, batch size.
              </p>
              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[580px] border-collapse text-left text-[13px]">
                  <thead>
                    <tr className="text-[#8A8479]">
                      <th className="py-2.5 font-medium">Trial</th>
                      <th className="py-2.5 font-medium">Phase</th>
                      <th className="py-2.5 text-right font-medium">Macro-F1</th>
                      <th className="py-2.5 text-right font-medium">Mel Recall</th>
                      <th className="py-2.5 text-right font-medium">Accuracy</th>
                      <th className="py-2.5 text-right font-medium">Time</th>
                    </tr>
                  </thead>
                  <tbody className="tabular-nums">
                    {MODEL_C_SWEEP.map((r) => (
                      <tr
                        key={r.trial}
                        className={
                          r.winner
                            ? 'rounded-xl bg-[#E85D3F]/[0.1] font-semibold'
                            : 'odd:bg-[#F6F3EE]/60'
                        }
                      >
                        <td className="rounded-l-xl px-2.5 py-2.5 text-[#171614]">{r.trial}</td>
                        <td className="py-2.5 text-[#5E5A52]">{r.phase}</td>
                        <td className="py-2.5 text-right font-bold text-[#171614]">
                          {r.macroF1.toFixed(4)}
                        </td>
                        <td className="py-2.5 text-right font-medium text-[#E85D3F]">
                          {(r.melRecall * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 text-right text-[#171614]">
                          {(r.accuracy * 100).toFixed(1)}%
                        </td>
                        <td className="rounded-r-xl px-2.5 py-2.5 text-right text-[#5E5A52]">
                          {r.minutes.toFixed(1)}m
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-[28px] bg-[#FDFCFA] p-6 shadow-[0_14px_38px_-22px_rgba(23,22,20,0.16)] sm:p-8">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="font-display text-[22px] font-bold text-[#171614]">
                  Architecture-Factor Study: Classifier Head Width
                </h2>
                <span className="text-[12px] font-semibold text-[#0E9F8B]">
                  Model B · Cached T4 · Seed 42
                </span>
              </div>
              <p className="mt-1.5 text-[14px] text-[#5E5A52]">
                Varying <code className="rounded bg-[#F3EFE8] px-1.5 py-0.5 text-[12px]">model.head_units</code> (64 / 128 / 256) traces a clean bias–variance curve: 64 underfits, 256 overfits by epoch 8, and <strong>128</strong> wins decisively on Macro-F1 and Val Loss.
              </p>
              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[580px] border-collapse text-left text-[13px]">
                  <thead>
                    <tr className="text-[#8A8479]">
                      <th className="py-2.5 font-medium">Head Width</th>
                      <th className="py-2.5 text-right font-medium">Trainable</th>
                      <th className="py-2.5 text-right font-medium">Macro-F1</th>
                      <th className="py-2.5 text-right font-medium">Accuracy</th>
                      <th className="py-2.5 text-right font-medium">Mel Recall</th>
                      <th className="py-2.5 text-right font-medium">Val Loss</th>
                      <th className="py-2.5 text-right font-medium">Fit</th>
                    </tr>
                  </thead>
                  <tbody className="tabular-nums">
                    {HEAD_WIDTH_STUDY.map((h) => (
                      <tr
                        key={h.label}
                        className={
                          h.winner
                            ? 'rounded-xl bg-[#0E9F8B]/[0.12] font-semibold'
                            : 'odd:bg-[#F6F3EE]/60'
                        }
                      >
                        <td className="rounded-l-xl px-2.5 py-2.5 text-[#171614]">{h.label}</td>
                        <td className="py-2.5 text-right text-[#5E5A52]">{h.trainableParams}</td>
                        <td className="py-2.5 text-right font-bold text-[#171614]">
                          {h.macroF1.toFixed(4)}
                        </td>
                        <td className="py-2.5 text-right text-[#171614]">
                          {(h.accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 text-right font-medium text-[#E85D3F]">
                          {(h.melRecall * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 text-right text-[#5E5A52]">{h.valLoss.toFixed(4)}</td>
                        <td className="rounded-r-xl px-2.5 py-2.5 text-right text-[#5E5A52]">
                          {h.diagnosis}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="flex flex-col gap-6 lg:col-span-4">
            <div className="rounded-[28px] bg-[#FDFCFA] p-6 shadow-[0_14px_38px_-22px_rgba(23,22,20,0.16)]">
              <h3 className="font-display text-[19px] font-bold text-[#171614]">
                3-Seed Stability Showdown
              </h3>
              <p className="mt-1.5 text-[13px] text-[#5E5A52]">
                Batch 64 wins on mean Macro-F1, 4× lower variance, and melanoma recall.
              </p>
              <div className="mt-4 space-y-3">
                {FINALIST_SEEDS.map((f) => (
                  <div
                    key={f.candidate}
                    className={`rounded-[20px] p-4 tabular-nums ${
                      f.selected ? 'bg-[#14171F] text-[#FDFCFA]' : 'bg-[#F3EFE8] text-[#171614]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-display font-bold">{f.candidate}</span>
                      {f.selected && (
                        <span className="text-[11px] font-semibold text-[#0E9F8B]">Selected</span>
                      )}
                    </div>
                    <div className="mt-1.5 font-display text-[24px] font-bold">
                      {f.mean.toFixed(4)}{' '}
                      <span
                        className={`text-[13px] font-normal ${
                          f.selected ? 'text-white/60' : 'text-[#5E5A52]'
                        }`}
                      >
                        ± {f.std.toFixed(4)}
                      </span>
                    </div>
                    <div
                      className={`mt-1 text-[12px] ${
                        f.selected ? 'text-white/65' : 'text-[#5E5A52]'
                      }`}
                    >
                      Seeds 42 / 43 / 44: {f.s42.toFixed(3)} · {f.s43.toFixed(3)} · {f.s44.toFixed(3)}
                    </div>
                    <div className="mt-1 text-[12px] font-medium text-[#E85D3F]">
                      Melanoma recall: {(f.melMean * 100).toFixed(2)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-[28px] bg-graphite-grain p-6 text-[#FDFCFA] shadow-[0_20px_50px_-22px_rgba(0,0,0,0.55)]">
              <div className="inline-flex items-center gap-1.5 text-[12px] font-medium text-[#D8B480]">
                <Zap className="h-3.5 w-3.5" />
                Manual tf.GradientTape Verification
              </div>
              <h3 className="mt-2 font-display text-[18px] font-bold">Single SGD Step Verified</h3>
              <p className="mt-2 text-[13px] leading-relaxed text-[#A9A59D]">
                14 real training images (2 per class). Classifier weights updated cleanly while the
                frozen ResNet-50 backbone stayed bit-identical.
              </p>
              <div className="mt-4 grid grid-cols-2 gap-3 tabular-nums">
                <div className="rounded-2xl bg-white/[0.06] p-3">
                  <div className="text-[11px] text-[#A9A59D]">Before</div>
                  <div className="font-display text-[18px] font-bold">0.661004</div>
                </div>
                <div className="rounded-2xl bg-[#0E9F8B]/20 p-3">
                  <div className="text-[11px] text-[#5EEAD4]">After (−0.0182)</div>
                  <div className="font-display text-[18px] font-bold text-[#5EEAD4]">0.642820</div>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}
