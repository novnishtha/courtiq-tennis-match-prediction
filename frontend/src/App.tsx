import { useEffect, useState } from 'react'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { api } from './lib/api'
import { Layout } from './components/Layout'
import { HomePage } from './pages/HomePage'
import { PredictPage } from './pages/PredictPage'
import { PlayersPage } from './pages/PlayersPage'
import { H2HPage } from './pages/H2HPage'
import { InsightsPage } from './pages/InsightsPage'
import { AboutPage } from './pages/AboutPage'

export function App() {
  const [localMaxDate, setLocalMaxDate] = useState<string | undefined>()

  useEffect(() => {
    const controller = new AbortController()
    api
      .health(controller.signal)
      .then((h) => setLocalMaxDate(h.local_max_date))
      .catch(() => {})
    return () => controller.abort()
  }, [])

  return (
    <BrowserRouter>
      <Layout localMaxDate={localMaxDate}>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/predict" element={<PredictPage />} />
          <Route path="/players" element={<PlayersPage />} />
          <Route path="/h2h" element={<H2HPage />} />
          <Route path="/insights" element={<InsightsPage />} />
          <Route path="/about" element={<AboutPage />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}

export default App
