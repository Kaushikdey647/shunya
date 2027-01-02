import { Route, Routes } from 'react-router-dom'
import AppShell from './components/AppShell'
import './layout.css'
import AlgorithmPage from './pages/AlgorithmPage'
import BacktestDetailPage from './pages/BacktestDetailPage'
import BacktestsListPage from './pages/BacktestsListPage'
import DashboardPage from './pages/DashboardPage'
import DataSummaryPage from './pages/DataSummaryPage'
import DownloadsPage from './pages/DownloadsPage'
import InstrumentDetailPage from './pages/InstrumentDetailPage'
import LandingPage from './pages/LandingPage'
import LivePage from './pages/LivePage'
import ExperimentPage from './pages/ExperimentPage'
import ModelsPage from './pages/ModelsPage'
import NewExperimentPage from './pages/NewExperimentPage'
import TrainedModelPage from './pages/TrainedModelPage'
import ScenarioSuitePage from './pages/ScenarioSuitePage'
import ScenariosPage from './pages/ScenariosPage'
import SearchResultsPage from './pages/SearchResultsPage'
import SettingsPage from './pages/SettingsPage'
import StudioPage from './pages/StudioPage'
import UniverseDetailPage from './pages/UniverseDetailPage'
import UniverseListPage from './pages/UniverseListPage'

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<LandingPage />} />
      <Route element={<AppShell />}>
        <Route path="dashboard" element={<DashboardPage />} />
        <Route path="search" element={<SearchResultsPage />} />
        <Route path="instruments/:symbol" element={<InstrumentDetailPage />} />
        <Route path="studio" element={<StudioPage />} />
        <Route path="studio/:alphaId" element={<AlgorithmPage />} />
        <Route path="models" element={<ModelsPage />} />
        <Route path="models/new" element={<NewExperimentPage />} />
        <Route path="models/:experimentId" element={<ExperimentPage />} />
        <Route path="models/:experimentId/:jobId" element={<TrainedModelPage />} />
        <Route path="backtests" element={<BacktestsListPage />} />
        <Route path="backtests/:jobId" element={<BacktestDetailPage />} />
        <Route path="scenarios" element={<ScenariosPage />} />
        <Route path="scenarios/:suiteId" element={<ScenarioSuitePage />} />
        <Route path="data" element={<DataSummaryPage />} />
        <Route path="downloads" element={<DownloadsPage />} />
        <Route path="universe" element={<UniverseListPage />} />
        <Route path="universe/:id" element={<UniverseDetailPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="live" element={<LivePage />} />
      </Route>
    </Routes>
  )
}
