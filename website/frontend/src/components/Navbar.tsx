import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { NavLink, useLocation, useNavigate } from 'react-router-dom'
import gsap from 'gsap'
import { Command, Menu, X } from 'lucide-react'

const LINKS = [
  { to: '/', label: 'Overview' },
  { to: '/lab', label: 'Live Lab' },
  { to: '/models', label: 'Models' },
  { to: '/evaluation', label: 'Evaluation' },
  { to: '/team', label: 'Team' },
]

export function Navbar({
  liveCount,
  onOpenCommand,
}: {
  liveCount: number
  onOpenCommand: () => void
}) {
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const isHeroDark = pathname === '/'

  const knobRef = useRef<HTMLDivElement>(null)
  const linkRefs = useRef<Record<string, HTMLAnchorElement | null>>({})
  const mounted = useRef(false)

  useEffect(() => {
    setOpen(false)
  }, [pathname])

  const moveKnob = (animate: boolean) => {
    const el = linkRefs.current[pathname]
    const knob = knobRef.current
    if (!el || !knob) return
    const x = el.offsetLeft
    const w = el.offsetWidth
    if (!animate) {
      gsap.set(knob, { x, width: w, scaleX: 1 })
      return
    }
    // Tip #5: Stretch moving knob 12% while gliding
    const tl = gsap.timeline({ overwrite: 'auto' })
    tl.to(knob, { x, width: w, duration: 0.3, ease: 'power2.inOut' })
      .to(knob, { scaleX: 1.12, duration: 0.12, ease: 'power1.out' }, 0)
      .to(knob, { scaleX: 1, duration: 0.18, ease: 'power2.out' }, 0.12)
  }

  useLayoutEffect(() => {
    moveKnob(mounted.current)
    mounted.current = true
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname])

  useEffect(() => {
    const onResize = () => moveKnob(false)
    window.addEventListener('resize', onResize)
    document.fonts?.ready.then(() => moveKnob(false))
    return () => window.removeEventListener('resize', onResize)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pathname])

  return (
    <header className="pointer-events-none fixed inset-x-0 top-3.5 z-50 px-4 sm:px-8">
      <div
        className={`pointer-events-auto mx-auto flex h-13 max-w-[1220px] items-center justify-between rounded-full px-3.5 sm:px-5 transition-colors duration-300 ${
          isHeroDark ? 'dock-dark text-white' : 'dock-light text-[#171614]'
        }`}
      >
        <NavLink to="/" className="flex items-center gap-2.5 pl-1 font-display text-[15px] font-bold tracking-[-0.02em]">
          <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[#E85D3F] text-[12px] font-bold text-white shadow-[0_4px_14px_rgba(232,93,63,0.45)]">
            D
          </span>
          <span>DermaScope</span>
        </NavLink>

        {/* Desktop sliding indicator nav */}
        <nav className="relative hidden items-center md:flex" aria-label="Primary">
          <div
            ref={knobRef}
            aria-hidden="true"
            className={`gpu-anim pointer-events-none absolute top-0 bottom-0 left-0 rounded-full ${
              isHeroDark ? 'bg-white/[0.12]' : 'bg-[#171614]/[0.08]'
            }`}
          />
          {LINKS.map((link) => {
            const active = pathname === link.to
            return (
              <NavLink
                key={link.to}
                ref={(el) => {
                  linkRefs.current[link.to] = el
                }}
                to={link.to}
                end={link.to === '/'}
                className={`relative z-10 px-4 py-1.5 text-[14px] font-medium transition-colors duration-200 ${
                  active
                    ? isHeroDark
                      ? 'text-white'
                      : 'text-[#171614]'
                    : isHeroDark
                      ? 'text-white/65 hover:text-white'
                      : 'text-[#5E5A52] hover:text-[#171614]'
                }`}
              >
                {link.label}
              </NavLink>
            )
          })}
        </nav>

        <div className="hidden items-center gap-2.5 md:flex">
          <button
            type="button"
            onClick={onOpenCommand}
            className={`press-tactile inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[12px] font-medium ${
              isHeroDark
                ? 'bg-white/[0.08] text-white/75 hover:bg-white/[0.14] hover:text-white'
                : 'bg-[#171614]/[0.06] text-[#5E5A52] hover:bg-[#171614]/[0.1] hover:text-[#171614]'
            }`}
            title="Open Command Menu (Ctrl+K)"
          >
            <Command className="h-3.5 w-3.5" />
            <span>K</span>
          </button>

          <button
            type="button"
            onClick={() => navigate('/lab')}
            className="press-tactile inline-flex items-center gap-2 rounded-full bg-[#E85D3F] px-4 py-1.5 text-[13px] font-semibold text-white shadow-[0_6px_20px_-4px_rgba(232,93,63,0.6)] hover:bg-[#D95134]"
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                liveCount > 0 ? 'bg-[#6EF2C8]' : 'bg-white/90'
              }`}
            />
            {liveCount > 0 ? `${liveCount}/3 Live` : 'Try Live Lab'}
          </button>
        </div>

        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="press-tactile inline-flex h-9 w-9 items-center justify-center rounded-full md:hidden"
          aria-label="Toggle navigation"
        >
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {open && (
        <div
          className={`pointer-events-auto mx-auto mt-2 max-w-[1220px] rounded-[24px] p-4 md:hidden ${
            isHeroDark ? 'dock-dark text-white' : 'dock-light text-[#171614]'
          }`}
        >
          <nav className="flex flex-col gap-1.5">
            {LINKS.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.to === '/'}
                className="rounded-xl px-3.5 py-2.5 text-[15px] font-medium"
              >
                {link.label}
              </NavLink>
            ))}
          </nav>
        </div>
      )}
    </header>
  )
}
