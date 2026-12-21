import { NavLink } from 'react-router-dom'

export function Footer() {
  return (
    <footer className="bg-[#090A0D] text-[#A29F97]">
      <div className="mx-auto max-w-[1220px] px-5 py-12 sm:px-8 lg:px-10">
        <div className="flex flex-col justify-between gap-8 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <div className="flex items-center gap-2.5 font-display text-[16px] font-bold text-[#FDFCFA]">
              <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#E85D3F] text-[11px] text-white">
                D
              </span>
              DermaScope · HAM10000
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-[#8E8B84]">
              Academic course project for AIE231 Neural Networks at Alamein International University,
              trained on HAM10000 (Tschandl et al., 2018, CC BY-NC 4.0). Not a certified medical
              device — predictions must never be used for clinical diagnosis or treatment.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-6 text-[13px]">
            <NavLink to="/" className="transition-colors hover:text-white">
              Overview
            </NavLink>
            <NavLink to="/lab" className="transition-colors hover:text-white">
              Live Lab
            </NavLink>
            <NavLink to="/models" className="transition-colors hover:text-white">
              Models
            </NavLink>
            <NavLink to="/evaluation" className="transition-colors hover:text-white">
              Evaluation
            </NavLink>
            <NavLink to="/team" className="transition-colors hover:text-white">
              Team
            </NavLink>
          </div>
        </div>
      </div>
    </footer>
  )
}
