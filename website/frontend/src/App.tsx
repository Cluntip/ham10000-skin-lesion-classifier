import { useCallback, useEffect, useState } from 'react'
import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom'
import { Navbar } from './components/Navbar'
import { Footer } from './components/Footer'
import { CommandMenu } from './components/CommandMenu'
import { OverviewPage } from './pages/OverviewPage'
import { LiveLabPage } from './pages/LiveLabPage'
import { ModelsPage } from './pages/ModelsPage'
import { EvaluationPage } from './pages/EvaluationPage'
import { TeamPage } from './pages/TeamPage'

function ScrollToTop() {
  const { pathname } = useLocation()
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior })
  }, [pathname])
  return null
}

export function App() {
  const [liveCount, setLiveCount] = useState(0)
  const [cmdOpen, setCmdOpen] = useState(false)

  const refreshHealth = useCallback(async () => {
    try {
      const res = await fetch('/api/health')
      if (!res.ok) return
      const data = await res.json()
      setLiveCount(Array.isArray(data.live_models) ? data.live_models.length : 0)
    } catch {
      setLiveCount(0)
    }
  }, [])

  useEffect(() => {
    refreshHealth()
  }, [refreshHealth])

  // Global Ctrl+K / Cmd+K Command Menu shortcut (UI Tip #3 & #4)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCmdOpen((v) => !v)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <BrowserRouter>
      <ScrollToTop />
      <div className="flex min-h-screen flex-col bg-[#090A0D]">
        <Navbar liveCount={liveCount} onOpenCommand={() => setCmdOpen(true)} />
        <main className="flex-1">
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/lab" element={<LiveLabPage onReloadModels={refreshHealth} />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/evaluation" element={<EvaluationPage />} />
            <Route path="/team" element={<TeamPage />} />
          </Routes>
        </main>
        <Footer />
        <CommandMenu open={cmdOpen} onClose={() => setCmdOpen(false)} />
      </div>
    </BrowserRouter>
  )
}

export default App
