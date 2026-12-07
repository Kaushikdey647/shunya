import { ApiError, apiFetch } from './client'
import type {
  AppRuntimeTunables,
  AppSettingsResponse,
  LiveDeployBody,
  LiveKillLevel,
  LiveKillResult,
  LiveRun,
  LiveRunDetail,
  LiveSleeve,
  LiveStatus,
  MarketClockResponse,
  AlphaAssistBacktestReviewRequest,
  AlphaAssistBacktestReviewResponse,
  AlphaAssistBodyResponse,
  AlphaCreate,
  AlphaLintBodyResponse,
  AlphaOut,
  AlphaPatch,
  BacktestCreate,
  BacktestJobOut,
  BacktestLogLine,
  BacktestResultPayload,
  DashboardBucketParam,
  DataDashboardResponse,
  DataSummaryRequest,
  DataSummaryResponse,
  DownloadCreate,
  HealthResponse,
  IngestJobOut,
  InstrumentOhlcvResponse,
  InstrumentSearchResponse,
  InstrumentTickerNewsResponse,
  EquityIndexOut,
  UniverseCreate,
  UniverseMemberOut,
  UniverseMembersMutationOut,
  UniverseOut,
  UniversePatch,
  UniverseReturnAnalyticsOut,
  UniverseSummaryOut,
  UniverseTickerListOut,
  MarketHeadlinesResponse,
  MarketMoversResponse,
  MarketSnapshotResponse,
  MoversKind,
} from './types'

export async function getHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>('/health', { method: 'GET' })
}

export async function getAppSettings(): Promise<AppSettingsResponse> {
  return apiFetch<AppSettingsResponse>('/settings/app', { method: 'GET' })
}

export async function getMarketClock(): Promise<MarketClockResponse> {
  return apiFetch<MarketClockResponse>('/settings/market-clock', { method: 'GET' })
}

export async function patchAppSettings(
  body: Partial<AppRuntimeTunables>,
  tradeDeskToken: string,
): Promise<AppSettingsResponse> {
  return apiFetch<AppSettingsResponse>('/settings/app', {
    method: 'PATCH',
    body: JSON.stringify(body),
    headers: { 'X-Shunya-Trade-Desk-Token': tradeDeskToken },
  })
}

function tradeDeskHeaders(tradeDeskToken: string): HeadersInit {
  return { 'X-Shunya-Trade-Desk-Token': tradeDeskToken }
}

export async function postMarketSnapshot(body: {
  symbols: string[]
}): Promise<MarketSnapshotResponse> {
  return apiFetch<MarketSnapshotResponse>('/market/snapshot', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function getMarketMovers(params: {
  kind: MoversKind
  limit?: number
}): Promise<MarketMoversResponse> {
  const sp = new URLSearchParams({ kind: params.kind })
  if (params.limit != null) sp.set('limit', String(params.limit))
  return apiFetch<MarketMoversResponse>(`/market/movers?${sp.toString()}`, {
    method: 'GET',
  })
}

export async function getMarketHeadlines(params?: {
  limit?: number
}): Promise<MarketHeadlinesResponse> {
  const sp = new URLSearchParams()
  if (params?.limit != null) sp.set('limit', String(params.limit))
  const q = sp.toString()
  return apiFetch<MarketHeadlinesResponse>(
    `/market/headlines${q ? `?${q}` : ''}`,
    { method: 'GET' },
  )
}

export async function listEquityIndices(): Promise<EquityIndexOut[]> {
  return apiFetch<EquityIndexOut[]>('/indices', { method: 'GET' })
}

export async function listUniverses(params?: {
  limit?: number
  offset?: number
}): Promise<UniverseOut[]> {
  const sp = new URLSearchParams()
  if (params?.limit != null) sp.set('limit', String(params.limit))
  if (params?.offset != null) sp.set('offset', String(params.offset))
  const q = sp.toString()
  return apiFetch<UniverseOut[]>(`/universes${q ? `?${q}` : ''}`, { method: 'GET' })
}

export async function createUniverse(body: UniverseCreate): Promise<UniverseOut> {
  return apiFetch<UniverseOut>('/universes', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function getUniverse(universeId: string): Promise<UniverseOut> {
  return apiFetch<UniverseOut>(`/universes/${encodeURIComponent(universeId)}`, { method: 'GET' })
}

export async function patchUniverse(
  universeId: string,
  body: UniversePatch,
): Promise<UniverseOut> {
  return apiFetch<UniverseOut>(`/universes/${encodeURIComponent(universeId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  })
}

export async function deleteUniverse(universeId: string): Promise<void> {
  await apiFetch<void>(`/universes/${encodeURIComponent(universeId)}`, { method: 'DELETE' })
}

export async function listUniverseMembers(
  universeId: string,
  params?: { limit?: number; offset?: number },
): Promise<UniverseMemberOut[]> {
  const sp = new URLSearchParams()
  if (params?.limit != null) sp.set('limit', String(params.limit))
  if (params?.offset != null) sp.set('offset', String(params.offset))
  const q = sp.toString()
  return apiFetch<UniverseMemberOut[]>(
    `/universes/${encodeURIComponent(universeId)}/members${q ? `?${q}` : ''}`,
    { method: 'GET' },
  )
}

export async function getUniverseTickers(universeId: string): Promise<UniverseTickerListOut> {
  return apiFetch<UniverseTickerListOut>(
    `/universes/${encodeURIComponent(universeId)}/tickers`,
    { method: 'GET' },
  )
}

export async function getUniverseSummary(universeId: string): Promise<UniverseSummaryOut> {
  return apiFetch<UniverseSummaryOut>(
    `/universes/${encodeURIComponent(universeId)}/summary`,
    { method: 'GET' },
  )
}

export async function getUniverseReturnAnalytics(
  universeId: string,
  params?: {
    period?: string
    interval?: string
    source?: string
    max_members?: number
    n_pca_components?: number
  },
): Promise<UniverseReturnAnalyticsOut> {
  const sp = new URLSearchParams()
  if (params?.period != null) sp.set('period', params.period)
  if (params?.interval != null) sp.set('interval', params.interval)
  if (params?.source != null) sp.set('source', params.source)
  if (params?.max_members != null) sp.set('max_members', String(params.max_members))
  if (params?.n_pca_components != null) sp.set('n_pca_components', String(params.n_pca_components))
  const q = sp.toString()
  return apiFetch<UniverseReturnAnalyticsOut>(
    `/universes/${encodeURIComponent(universeId)}/return-analytics${q ? `?${q}` : ''}`,
    { method: 'GET' },
  )
}

export async function addUniverseMembers(
  universeId: string,
  body: { tickers: string[] },
): Promise<UniverseMembersMutationOut> {
  return apiFetch<UniverseMembersMutationOut>(
    `/universes/${encodeURIComponent(universeId)}/members`,
    {
      method: 'POST',
      body: JSON.stringify({ tickers: body.tickers }),
    },
  )
}

export async function removeUniverseMembers(
  universeId: string,
  tickers: string[],
): Promise<UniverseMembersMutationOut> {
  const sp = new URLSearchParams()
  for (const t of tickers) {
    if (t.trim()) sp.append('tickers', t.trim().toUpperCase())
  }
  const q = sp.toString()
  return apiFetch<UniverseMembersMutationOut>(
    `/universes/${encodeURIComponent(universeId)}/members${q ? `?${q}` : ''}`,
    { method: 'DELETE' },
  )
}

export async function replaceUniverseMembers(
  universeId: string,
  body: { tickers: string[] },
): Promise<UniverseMembersMutationOut> {
  return apiFetch<UniverseMembersMutationOut>(
    `/universes/${encodeURIComponent(universeId)}/members`,
    {
      method: 'PUT',
      body: JSON.stringify({ tickers: body.tickers }),
    },
  )
}

export async function listAlphas(params: {
  limit?: number
  offset?: number
}): Promise<AlphaOut[]> {
  const sp = new URLSearchParams()
  if (params.limit != null) sp.set('limit', String(params.limit))
  if (params.offset != null) sp.set('offset', String(params.offset))
  const q = sp.toString()
  return apiFetch<AlphaOut[]>(`/alphas${q ? `?${q}` : ''}`, { method: 'GET' })
}

export async function getAlpha(alphaId: string): Promise<AlphaOut> {
  return apiFetch<AlphaOut>(`/alphas/${encodeURIComponent(alphaId)}`, {
    method: 'GET',
  })
}

export async function createAlpha(body: AlphaCreate): Promise<AlphaOut> {
  return apiFetch<AlphaOut>('/alphas', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function patchAlpha(
  alphaId: string,
  body: AlphaPatch,
): Promise<AlphaOut> {
  return apiFetch<AlphaOut>(`/alphas/${encodeURIComponent(alphaId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  })
}

export async function deleteAlpha(alphaId: string): Promise<void> {
  await apiFetch<void>(`/alphas/${encodeURIComponent(alphaId)}`, {
    method: 'DELETE',
  })
}

export async function postAlphaLintBody(body: {
  source_body: string
}): Promise<AlphaLintBodyResponse> {
  return apiFetch<AlphaLintBodyResponse>('/alphas/lint-body', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function postAlphaAssistBody(body: {
  source_body: string
  alpha_name?: string | null
  alpha_description?: string | null
}): Promise<AlphaAssistBodyResponse> {
  return apiFetch<AlphaAssistBodyResponse>('/alphas/assist-body', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function postAlphaAssistBacktestReview(
  body: AlphaAssistBacktestReviewRequest,
): Promise<AlphaAssistBacktestReviewResponse> {
  return apiFetch<AlphaAssistBacktestReviewResponse>('/alphas/assist-backtest-review', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function listBacktests(params: {
  limit?: number
  offset?: number
  alpha_id?: string | null
  status?: string | null
}): Promise<BacktestJobOut[]> {
  const sp = new URLSearchParams()
  if (params.limit != null) sp.set('limit', String(params.limit))
  if (params.offset != null) sp.set('offset', String(params.offset))
  if (params.alpha_id) sp.set('alpha_id', params.alpha_id)
  if (params.status) sp.set('status', params.status)
  const q = sp.toString()
  return apiFetch<BacktestJobOut[]>(`/backtests${q ? `?${q}` : ''}`, {
    method: 'GET',
  })
}

export async function deleteBacktest(jobId: string): Promise<void> {
  await apiFetch<void>(`/backtests/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
  })
}

export async function deleteBacktestsBatch(
  ids: string[],
): Promise<{ deleted: number }> {
  return apiFetch<{ deleted: number }>('/backtests/delete-batch', {
    method: 'POST',
    body: JSON.stringify({ ids }),
  })
}

export async function getBacktest(jobId: string): Promise<BacktestJobOut> {
  return apiFetch<BacktestJobOut>(`/backtests/${encodeURIComponent(jobId)}`, {
    method: 'GET',
  })
}

export async function getBacktestLogs(jobId: string): Promise<BacktestLogLine[]> {
  try {
    return await apiFetch<BacktestLogLine[]>(
      `/backtests/${encodeURIComponent(jobId)}/logs`,
      { method: 'GET' },
    )
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return []
    throw e
  }
}

export async function getBacktestResult(
  jobId: string,
): Promise<BacktestResultPayload> {
  return apiFetch<BacktestResultPayload>(
    `/backtests/${encodeURIComponent(jobId)}/result`,
    { method: 'GET' },
  )
}

export async function enqueueBacktest(
  body: BacktestCreate,
): Promise<BacktestJobOut> {
  return apiFetch<BacktestJobOut>('/backtests', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function postDataSummary(
  body: DataSummaryRequest,
): Promise<DataSummaryResponse> {
  return apiFetch<DataSummaryResponse>('/data', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function getDataDashboard(params: {
  feed?: 'sip' | 'iex'
  bucket?: DashboardBucketParam
  max_buckets?: number
}): Promise<DataDashboardResponse> {
  const sp = new URLSearchParams()
  if (params.feed != null) sp.set('feed', params.feed)
  if (params.bucket != null) sp.set('bucket', params.bucket)
  if (params.max_buckets != null) sp.set('max_buckets', String(params.max_buckets))
  const q = sp.toString()
  return apiFetch<DataDashboardResponse>(`/data/dashboard${q ? `?${q}` : ''}`, {
    method: 'GET',
  })
}

export async function searchInstruments(q: string): Promise<InstrumentSearchResponse> {
  const qs = new URLSearchParams({ q })
  return apiFetch<InstrumentSearchResponse>(`/instruments/search?${qs.toString()}`, {
    method: 'GET',
  })
}

/** Path to instrument detail; optional `quoteType` from search for optimistic UI. */
export function instrumentDetailPath(symbol: string, quoteType?: string | null): string {
  const enc = encodeURIComponent(symbol)
  const t = quoteType?.trim()
  if (t) return `/instruments/${enc}?qt=${encodeURIComponent(t)}`
  return `/instruments/${enc}`
}

export async function getInstrumentNews(
  symbol: string,
  params?: { limit?: number },
): Promise<InstrumentTickerNewsResponse> {
  const sp = new URLSearchParams()
  if (params?.limit != null) sp.set('limit', String(params.limit))
  const q = sp.toString()
  return apiFetch<InstrumentTickerNewsResponse>(
    `/instruments/${encodeURIComponent(symbol)}/news${q ? `?${q}` : ''}`,
    { method: 'GET' },
  )
}

export async function getInstrumentOhlcv(
  symbol: string,
  params: { interval: string; period: string },
): Promise<InstrumentOhlcvResponse> {
  const qs = new URLSearchParams({
    interval: params.interval,
    period: params.period,
  })
  return apiFetch<InstrumentOhlcvResponse>(
    `/instruments/${encodeURIComponent(symbol)}/ohlcv?${qs.toString()}`,
    { method: 'GET' },
  )
}

// --- Live runner (local API proxies to the hosted service; trade-desk token) ---

export async function getLiveStatus(tradeDeskToken: string): Promise<LiveStatus> {
  return apiFetch<LiveStatus>('/live/status', { method: 'GET', headers: tradeDeskHeaders(tradeDeskToken) })
}

export async function liveKill(
  tradeDeskToken: string,
  body: { level: LiveKillLevel; reason: string },
): Promise<LiveKillResult> {
  return apiFetch<LiveKillResult>('/live/kill', {
    method: 'POST',
    body: JSON.stringify(body),
    headers: tradeDeskHeaders(tradeDeskToken),
  })
}

export async function liveResume(tradeDeskToken: string, reason: string): Promise<{ state: string }> {
  return apiFetch<{ state: string }>('/live/resume', {
    method: 'POST',
    body: JSON.stringify({ reason }),
    headers: tradeDeskHeaders(tradeDeskToken),
  })
}

export async function listLiveRuns(tradeDeskToken: string, bookId?: string): Promise<LiveRun[]> {
  const q = bookId ? `?book_id=${encodeURIComponent(bookId)}` : ''
  return apiFetch<LiveRun[]>(`/live/runs${q}`, { method: 'GET', headers: tradeDeskHeaders(tradeDeskToken) })
}

export async function getLiveRun(tradeDeskToken: string, runId: string): Promise<LiveRunDetail> {
  return apiFetch<LiveRunDetail>(`/live/runs/${encodeURIComponent(runId)}`, {
    method: 'GET',
    headers: tradeDeskHeaders(tradeDeskToken),
  })
}

export async function createLiveBook(
  tradeDeskToken: string,
  body: { name: string; capital_fraction: number; risk_config?: Record<string, unknown> },
): Promise<{ id: string }> {
  return apiFetch<{ id: string }>('/live/books', {
    method: 'POST',
    body: JSON.stringify(body),
    headers: tradeDeskHeaders(tradeDeskToken),
  })
}

export async function patchLiveSleeve(
  tradeDeskToken: string,
  bookId: string,
  sleeveId: string,
  patch: Partial<Pick<LiveSleeve, 'weight' | 'status' | 'ramp_days'>>,
): Promise<unknown> {
  return apiFetch<unknown>(`/live/books/${encodeURIComponent(bookId)}/sleeves/${encodeURIComponent(sleeveId)}`, {
    method: 'PATCH',
    body: JSON.stringify(patch),
    headers: tradeDeskHeaders(tradeDeskToken),
  })
}

export async function liveDeploy(
  tradeDeskToken: string,
  body: LiveDeployBody,
): Promise<{ version_id: string; sleeve_id?: string; n_tickers: number; warnings: string[] }> {
  return apiFetch<{ version_id: string; sleeve_id?: string; n_tickers: number; warnings: string[] }>('/live/deploy', {
    method: 'POST',
    body: JSON.stringify(body),
    headers: tradeDeskHeaders(tradeDeskToken),
  })
}

export async function startDownload(body: DownloadCreate): Promise<IngestJobOut> {
  return apiFetch<IngestJobOut>('/downloads', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export async function listDownloads(limit = 50): Promise<IngestJobOut[]> {
  return apiFetch<IngestJobOut[]>(`/downloads?limit=${limit}`, { method: 'GET' })
}
