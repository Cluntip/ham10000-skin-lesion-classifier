import { useEffect, useLayoutEffect, useRef } from 'react'
import gsap from 'gsap'

export interface TabOption<T extends string> {
  id: T
  label: string
}

interface SlidingTabsProps<T extends string> {
  options: readonly TabOption<T>[]
  value: T
  onChange: (value: T) => void
  theme?: 'dark' | 'light'
  size?: 'sm' | 'md'
}

/**
 * Shared-indicator segmented control (Tip #5: stretch moving knob 12% + Tip #20: reuse indicator).
 */
export function SlidingTabs<T extends string>({
  options,
  value,
  onChange,
  theme = 'light',
  size = 'md',
}: SlidingTabsProps<T>) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const knobRef = useRef<HTMLDivElement>(null)
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({})
  const mountedRef = useRef(false)

  const moveKnob = (animate: boolean) => {
    const activeBtn = btnRefs.current[value]
    const knob = knobRef.current
    if (!activeBtn || !knob) return
    const x = activeBtn.offsetLeft
    const w = activeBtn.offsetWidth

    if (!animate) {
      gsap.set(knob, { x, width: w, scaleX: 1 })
      return
    }

    const tl = gsap.timeline({ overwrite: 'auto' })
    tl.to(knob, {
      x,
      width: w,
      duration: 0.28,
      ease: 'power2.inOut',
    })
      .to(knob, { scaleX: 1.12, duration: 0.11, ease: 'power1.out' }, 0)
      .to(knob, { scaleX: 1, duration: 0.17, ease: 'power2.out' }, 0.11)
  }

  useLayoutEffect(() => {
    moveKnob(mountedRef.current)
    mountedRef.current = true
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value])

  useEffect(() => {
    const onResize = () => moveKnob(false)
    window.addEventListener('resize', onResize)
    document.fonts?.ready.then(() => moveKnob(false))
    return () => window.removeEventListener('resize', onResize)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value])

  const isDark = theme === 'dark'

  return (
    <div
      ref={wrapRef}
      className={`relative inline-flex items-center rounded-full p-1 ${
        isDark ? 'bg-white/[0.07]' : 'bg-[#E9E4DA]'
      }`}
    >
      <div
        ref={knobRef}
        aria-hidden="true"
        className={`gpu-anim pointer-events-none absolute top-1 bottom-1 left-0 rounded-full ${
          isDark
            ? 'bg-[#FDFCFA] shadow-[0_2px_10px_rgba(0,0,0,0.35)]'
            : 'bg-[#171614] shadow-[0_4px_14px_rgba(23,22,20,0.22)]'
        }`}
      />
      {options.map((opt) => {
        const active = opt.id === value
        return (
          <button
            key={opt.id}
            ref={(el) => {
              btnRefs.current[opt.id] = el
            }}
            type="button"
            onClick={() => onChange(opt.id)}
            className={`press-tactile relative z-10 whitespace-nowrap rounded-full font-medium transition-colors duration-200 ${
              size === 'sm' ? 'px-3.5 py-1.5 text-[13px]' : 'px-4 py-2 text-[14px]'
            } ${
              active
                ? isDark
                  ? 'text-[#171614]'
                  : 'text-[#FDFCFA]'
                : isDark
                  ? 'text-white/70 hover:text-white'
                  : 'text-[#5E5A52] hover:text-[#171614]'
            }`}
          >
            {opt.label}
          </button>
        )
      })}
    </div>
  )
}
