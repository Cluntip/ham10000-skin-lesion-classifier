import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import gsap from 'gsap'
import { ArrowRight, FlaskConical, Layers, BarChart3, Users, Sparkles, Search } from 'lucide-react'

interface CommandItem {
  id: string
  label: string
  hint: string
  to: string
  icon: React.ComponentType<{ className?: string }>
}

const COMMANDS: CommandItem[] = [
  { id: 'overview', label: 'Overview Story', hint: 'Home', to: '/', icon: Sparkles },
  { id: 'lab', label: 'Open Live Diagnostic Lab', hint: 'Compare Models A / B / C', to: '/lab', icon: FlaskConical },
  { id: 'mel', label: 'Inspect Confirmed Melanoma', hint: 'Live Lab · mel sample', to: '/lab?sample=melanoma_sample', icon: FlaskConical },
  { id: 'fail', label: 'Inspect Known Failure Case', hint: 'Live Lab · akiec -> bcc', to: '/lab?sample=failure_akiec_sample', icon: FlaskConical },
  { id: 'models', label: 'Models & Hand Parameter Counts', hint: 'A / B / C architectures', to: '/models', icon: Layers },
  { id: 'eval', label: 'Evaluation & Confusion Matrix', hint: 'Thermal 7×7 matrix + TFLite', to: '/evaluation', icon: BarChart3 },
  { id: 'team', label: 'Team & Citations', hint: 'AIU Squad', to: '/team', icon: Users },
]

export function CommandMenu({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [query, setQuery] = useState('')
  const [activeIdx, setActiveIdx] = useState(0)
  const panelRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const navigate = useNavigate()

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return COMMANDS
    return COMMANDS.filter(
      (c) => c.label.toLowerCase().includes(q) || c.hint.toLowerCase().includes(q),
    )
  }, [query])

  useEffect(() => {
    if (!open) return
    setQuery('')
    setActiveIdx(0)
    const id = requestAnimationFrame(() => inputRef.current?.focus())
    if (panelRef.current) {
      // Tip #10: Start popovers at 0.95 with ease-out
      gsap.fromTo(
        panelRef.current,
        { scale: 0.95, y: -8, autoAlpha: 0 },
        { scale: 1, y: 0, autoAlpha: 1, duration: 0.2, ease: 'power3.out' },
      )
    }
    return () => cancelAnimationFrame(id)
  }, [open])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose()
      } else if (e.key === 'ArrowDown') {
        e.preventDefault()
        setActiveIdx((i) => (i + 1) % Math.max(1, filtered.length))
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        setActiveIdx((i) => (i - 1 + Math.max(1, filtered.length)) % Math.max(1, filtered.length))
      } else if (e.key === 'Enter' && filtered[activeIdx]) {
        navigate(filtered[activeIdx].to)
        onClose()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, filtered, activeIdx, navigate, onClose])

  if (!open) return null

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-[80] flex items-start justify-center bg-black/55 px-4 pt-[14vh] backdrop-blur-sm"
    >
      <div
        ref={panelRef}
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-[540px] overflow-hidden rounded-[22px] bg-[#14171F] text-white shadow-[0_32px_90px_rgba(0,0,0,0.65)] ring-1 ring-white/10"
      >
        <div className="flex items-center gap-3 px-5 py-4">
          <Search className="h-4 w-4 text-white/45" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setActiveIdx(0)
            }}
            placeholder="Jump to a model, sample, or page..."
            className="w-full bg-transparent text-[15px] text-white placeholder:text-white/40 focus:outline-none"
          />
          <kbd className="rounded-md bg-white/10 px-2 py-0.5 text-[11px] text-white/60">ESC</kbd>
        </div>

        <div className="max-h-[340px] overflow-y-auto px-2 pb-2">
          {filtered.map((item, idx) => {
            const Icon = item.icon
            const selected = idx === activeIdx
            return (
              <button
                key={item.id}
                type="button"
                onMouseEnter={() => setActiveIdx(idx)}
                onClick={() => {
                  navigate(item.to)
                  onClose()
                }}
                className={`press-tactile flex w-full items-center justify-between rounded-2xl px-3.5 py-3 text-left transition-colors ${
                  selected ? 'bg-white/10 text-white' : 'text-white/75 hover:bg-white/[0.06]'
                }`}
              >
                <div className="flex items-center gap-3">
                  <Icon className={`h-4 w-4 ${selected ? 'text-[#E85D3F]' : 'text-white/50'}`} />
                  <div>
                    <div className="text-[14px] font-medium">{item.label}</div>
                    <div className="text-[12px] text-white/45">{item.hint}</div>
                  </div>
                </div>
                <ArrowRight className={`h-4 w-4 ${selected ? 'text-white' : 'text-white/25'}`} />
              </button>
            )
          })}
          {filtered.length === 0 && (
            <div className="px-4 py-8 text-center text-[14px] text-white/45">No matching view</div>
          )}
        </div>
      </div>
    </div>
  )
}
