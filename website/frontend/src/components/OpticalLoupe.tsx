import { useRef, useState } from 'react'
import gsap from 'gsap'
import { useGSAP } from '@gsap/react'

gsap.registerPlugin(useGSAP)

interface OpticalLoupeProps {
  src: string
  alt: string
  zoom?: number
  lensSize?: number
  className?: string
  children?: React.ReactNode
}

/**
 * Interactive dermatoscope optical lens magnifier powered by gsap.quickTo() (60fps compositor-only).
 */
export function OpticalLoupe({
  src,
  alt,
  zoom = 2.15,
  lensSize = 136,
  className = '',
  children,
}: OpticalLoupeProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const lensRef = useRef<HTMLDivElement>(null)
  const [active, setActive] = useState(false)
  const [bgPos, setBgPos] = useState({ x: 50, y: 50 })

  const xTo = useRef<gsap.QuickToFunc | null>(null)
  const yTo = useRef<gsap.QuickToFunc | null>(null)

  useGSAP(
    () => {
      if (!lensRef.current) return
      xTo.current = gsap.quickTo(lensRef.current, 'x', { duration: 0.22, ease: 'power3.out' })
      yTo.current = gsap.quickTo(lensRef.current, 'y', { duration: 0.22, ease: 'power3.out' })
    },
    { scope: containerRef },
  )

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = containerRef.current?.getBoundingClientRect()
    if (!rect) return
    const relX = e.clientX - rect.left
    const relY = e.clientY - rect.top
    xTo.current?.(relX - lensSize / 2)
    yTo.current?.(relY - lensSize / 2)
    setBgPos({
      x: Math.max(0, Math.min(100, (relX / rect.width) * 100)),
      y: Math.max(0, Math.min(100, (relY / rect.height) * 100)),
    })
  }

  return (
    <div
      ref={containerRef}
      onMouseEnter={() => setActive(true)}
      onMouseLeave={() => setActive(false)}
      onMouseMove={handleMove}
      className={`relative cursor-crosshair overflow-hidden select-none ${className}`}
    >
      <img src={src} alt={alt} className="h-full w-full object-cover" draggable={false} />

      {/* Optical magnifier ring */}
      <div
        ref={lensRef}
        aria-hidden="true"
        style={{
          width: lensSize,
          height: lensSize,
          backgroundImage: `url(${src})`,
          backgroundSize: `${zoom * 100}%`,
          backgroundPosition: `${bgPos.x}% ${bgPos.y}%`,
          opacity: active ? 1 : 0,
          transform: active ? 'scale(1)' : 'scale(0.88)',
        }}
        className="gpu-anim pointer-events-none absolute top-0 left-0 z-20 rounded-full ring-2 ring-[#D8B480]/90 shadow-[0_14px_38px_rgba(0,0,0,0.55),inset_0_0_24px_rgba(255,255,255,0.22)] transition-opacity duration-200"
      >
        <div className="absolute inset-0 rounded-full bg-gradient-to-br from-white/20 via-transparent to-black/25" />
        <div className="absolute top-1/2 left-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-1 ring-white/75" />
      </div>

      {children}
    </div>
  )
}
