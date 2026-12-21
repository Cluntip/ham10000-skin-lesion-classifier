import { useRef } from 'react'
import gsap from 'gsap'
import { useGSAP } from '@gsap/react'
import { TEAM_MEMBERS } from '../data/projectData'

gsap.registerPlugin(useGSAP)

export function TeamPage() {
  const ref = useRef<HTMLDivElement>(null)

  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.team-card', {
          y: 20,
          autoAlpha: 0,
          duration: 0.55,
          stagger: 0.04,
          ease: 'power2.out',
        })
      })
      return () => mm.revert()
    },
    { scope: ref },
  )

  return (
    <div ref={ref} className="bg-studio-ivory relative min-h-screen pt-22 pb-24 text-[#171614]">
      <div className="grain-overlay absolute inset-0 z-0" aria-hidden="true" />

      <div className="relative z-10 mx-auto max-w-[1220px] px-5 sm:px-8 lg:px-10">
        <div className="max-w-2xl">
          <h1 className="font-display text-[clamp(2rem,3.4vw,3.1rem)] font-bold leading-[1.06] tracking-[-0.025em] text-[#171614]">
            Built as a five-engineer ML squad
          </h1>
          <p className="mt-3 text-[16px] leading-relaxed text-[#5E5A52]">
            Every engineer owned a production module, merged via peer-reviewed pull requests, and
            ran controlled neural experiments.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
          {TEAM_MEMBERS.map((m) => (
            <article
              key={m.name}
              className="team-card gpu-anim flex flex-col justify-between rounded-[26px] bg-[#FDFCFA] p-6 shadow-[0_12px_32px_-20px_rgba(23,22,20,0.16)]"
            >
              <div>
                <div className="flex items-baseline justify-between gap-2">
                  <h2 className="font-display text-[21px] font-bold text-[#171614]">{m.name}</h2>
                  <span className="text-[12px] text-[#8A8479]">@{m.handle}</span>
                </div>
                <div className="mt-1 text-[13px] font-semibold text-[#E85D3F]">{m.role}</div>
                <p className="mt-4 text-[14px] leading-relaxed text-[#5E5A52]">{m.owns}</p>
              </div>
              <div className="mt-5 rounded-2xl bg-[#F3EFE8] p-3.5 text-[13px] font-medium text-[#171614]">
                {m.highlight}
              </div>
            </article>
          ))}
        </div>

        <section className="mt-12 grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="rounded-[26px] bg-[#FDFCFA] p-7 shadow-[0_12px_32px_-20px_rgba(23,22,20,0.16)] lg:col-span-7">
            <h2 className="font-display text-[20px] font-bold text-[#171614]">
              Dataset &amp; Citations
            </h2>
            <ul className="mt-4 space-y-3 text-[14px] leading-relaxed text-[#5E5A52]">
              <li>
                <strong className="text-[#171614]">HAM10000:</strong> P. Tschandl, C. Rosendahl,
                and H. Kittler, &ldquo;The HAM10000 dataset, a large collection of multi-source
                dermatoscopic images of common pigmented skin lesions,&rdquo; <em>Scientific Data</em>,
                vol. 5, 180161, 2018. License: CC BY-NC 4.0.
              </li>
              <li>
                <strong className="text-[#171614]">ResNet-50:</strong> K. He, X. Zhang, S. Ren, and
                J. Sun, &ldquo;Deep Residual Learning for Image Recognition,&rdquo; <em>CVPR</em>, 2016.
              </li>
            </ul>
          </div>

          <div className="rounded-[26px] bg-graphite-grain p-7 text-[#FDFCFA] lg:col-span-5">
            <h2 className="font-display text-[20px] font-bold">Reproducibility Guarantees</h2>
            <ul className="mt-4 space-y-2.5 text-[14px] text-[#B8B4AC]">
              <li>· Lesion-grouped 70/15/15 split verified via SHA-256</li>
              <li>· Single shared preprocessing across train and serving</li>
              <li>· Automated pytest suite running on GitHub Actions CI</li>
              <li>· Held-out test split locked behind explicit confirmation</li>
            </ul>
          </div>
        </section>
      </div>
    </div>
  )
}
