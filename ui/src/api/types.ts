/** API DTOs mirroring api OpenAPI — regenerate from `/openapi.json` (e.g. openapi-typescript) after backend schema changes. */
export type FeatureMode = 'full' | 'ohlcv_only'
export type TradingAxisMode = 'observed' | 'canonical'
export type MarketDataProvider = 'auto' | 'timescale'
export type SectorCapMode = 'rescale' | 'raise'
export type ConstraintsMode = 'rescale' | 'raise'

export interface FinTsRequest {
  start_date: string
  end_date: string
  ticker_list: string[]
  market_data_provider?: MarketDataProvider
  attach_fundamentals?: boolean
  feature_mode?: FeatureMode
  require_history_bars?: number | null
  trading_axis_mode?: TradingAxisMode
  strict_trading_grid?: boolean
  strict_provider_universe?: boolean
  strict_ohlcv?: boolean
  strict_empty?: boolean
}

export type ExecutionMode = 'open' | 'close'

export type BarDataset = 'daily' | 'preclose'

export interface CostModel {
  commission?: number
  slippage_frac?: number
  /** Square-root impact: this times sqrt(order value / day's dollar volume). */
  impact_frac?: number
  /** Yearly fee on the value of short positions. */
  borrow_rate?: number
  regulatory_fees?: boolean
}

export interface ConstraintsConfig {
  group_gross_cap_fraction?: number | null
  group_gross_cap_mode?: SectorCapMode
  group_column?: string
  group_net_cap_fraction?: number | null
  turnover_budget_fraction?: number | null
  adv_participation_fraction?: number | null
  constraints_mode?: ConstraintsMode
}

export interface FinBtConfig {
  cash?: number
  costs?: CostModel
  constraints?: ConstraintsConfig
  group_column?: string | null
  validate_finite_targets?: boolean
}

/** The `BACKTEST` dict of an algorithm file. */
export interface AlgorithmBacktest {
  index: string | null
  universe: string | null
  tickers: string[]
  tier: string | null
  benchmark: string | null
  include_test_period: boolean
  skip_missing: boolean
  finbt: FinBtConfig
}

export interface AlphaOut {
  /** Null when the file has never been valid. */
  id: string | null
  name: string
  file: string
  description: string | null
  source_code: string
  finstrat_config: Record<string, unknown>
  backtest: AlgorithmBacktest | null
  /** Why it cannot run; null when it can. */
  error: string | null
  warnings: string[]
  updated_at: string | null
}

export interface AlphaListOut {
  folder: string
  algorithms: AlphaOut[]
}

export interface AlphaAssistBacktestReviewRequest {
  source_code: string
  alpha_name?: string | null
  alpha_description?: string | null
  metrics: Record<string, unknown>
  result_summary?: Record<string, unknown> | null
}

export interface AlphaAssistBacktestReviewResponse {
  summary_points: string[]
  risk_points: string[]
}

export interface EquityIndexOut {
  code: string
  display_name: string
  member_count: number
}

export interface UniverseOut {
  id: string
  name: string
  description: string | null
  member_count: number
  created_at: string
  updated_at: string
}

export interface UniverseCreate {
  name: string
  description?: string | null
}

export interface UniversePatch {
  name?: string | null
  description?: string | null
}

export interface UniverseMemberOut {
  ticker: string
  long_name?: string | null
  sector_disp?: string | null
  industry_disp?: string | null
}

export interface UniverseMembersMutationOut {
  changed: number
  member_count: number
}

export interface UniverseBreakdownSlice {
  label: string
  count: number
  fraction: number
}

export interface UniverseSummaryOut {
  member_count: number
  classified_for_breakdown_count: number
  sector_breakdown: UniverseBreakdownSlice[]
  industry_breakdown: UniverseBreakdownSlice[]
  market_cap_coverage_count: number
  median_market_cap?: number | null
}

export interface UniverseTickerWeight {
  ticker: string
  weight: number
}

export interface UniverseConcentrationOut {
  hhi: number
  cr5: number
  cr10: number
  weight_mode: 'mcap' | 'equal'
  mcap_weights_partial: boolean
  top_holdings: UniverseTickerWeight[]
}

export interface UniverseXsVolPoint {
  date: string
  xs_vol: number
}

export interface UniversePcaScorePoint {
  date: string
  score: number
}

export interface UniverseTickerLoading {
  ticker: string
  loading: number
}

export interface UniversePcaLoadingsScatterPoint {
  ticker: string
  pc1_loading: number
  pc2_loading: number
}

export interface UniverseReturnAnalyticsOut {
  universe_id: string
  period: string
  interval: string
  source: string
  start_date: string
  end_date_exclusive: string
  tickers: string[]
  n_observations: number
  alignment: string
  correlation_simple: number[][]
  correlation_log: number[][]
  cross_sectional_vol: UniverseXsVolPoint[]
  pca_explained_variance_ratio: number[]
  pca_pc1_loadings: UniverseTickerLoading[]
  pca_pc2_loadings: UniverseTickerLoading[]
  pca_pc1_scores: UniversePcaScorePoint[]
  pca_loadings_scatter: UniversePcaLoadingsScatterPoint[]
  concentration: UniverseConcentrationOut
}

export interface UniverseTickerListOut {
  tickers: string[]
}

export type BacktestJobStatus = 'queued' | 'running' | 'succeeded' | 'failed'

export interface BacktestJobOut {
  id: string
  alpha_id: string
  alpha_name?: string | null
  index_code?: string | null
  universe_id?: string | null
  include_test_period_in_results?: boolean
  status: BacktestJobStatus
  error_message: string | null
  /** Stable failure code when the job failed (see API ErrorCode). */
  error_code?: string | null
  result_summary: Record<string, unknown> | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  suite_id?: string | null
  scenario_key?: string | null
}

export interface BacktestLogLine {
  ts: string
  message: string
}

export interface BacktestTargetHistoryRow {
  date: string
  targets: Record<string, unknown>
}

export interface BacktestGroupExposureRow {
  date: string
  gross_by_group: Record<string, unknown>
  net_by_group: Record<string, unknown>
}

/** Benchmark summary + optional `benchmark_equity_curve` (aligned buy-and-hold series). */
export type BacktestBenchmarkPayload = Record<string, unknown> & {
  error?: string
  kind?: 'ticker' | 'cap_weighted_universe'
  ticker?: string
  label?: string
  correlation?: number | null
  n_overlap?: number
  benchmark_total_return_pct?: number | null
  excess_return_pct?: number | null
  benchmark_equity_curve?: Record<string, unknown>[]
}

export interface BacktestTradeEvent {
  ts: string
  ticker: string
  side: string
  size: number | null
  price: number | null
  value: number | null
  /** Closed at the last close because the stock has no later bars (not a market fill). */
  delisted?: boolean
}

export interface YearlyReturn {
  year: number
  return_pct: number | null
}

/** Same signals rerun with the assumed costs multiplied. */
export interface CostScenario {
  multiplier: number
  total_return_pct: number | null
  cagr_pct: number | null
  sharpe_ratio: number | null
  max_drawdown_pct: number | null
}

export type LiquidityTier = 'top100' | 'top200' | 'top500' | 'top1000'

export interface ScenarioSuiteCreate {
  alpha_id: string
  tier: LiquidityTier
  warmup_days?: number
  finbt?: FinBtConfig
  include_test_period?: boolean
}

export interface ScenarioFeasibility {
  key: string
  label: string
  regime: string
  event: string
  start: string
  end: string
  data_start: string
  feasible: boolean
  reason: string | null
  members: number
  missing_tickers: string[]
  missing_dataset: BarDataset | null
}

export interface ScenarioResult extends ScenarioFeasibility {
  job_id: string | null
  status: BacktestJobStatus | null
  error_message: string | null
  metrics: Record<string, number | null> | null
}

export interface ScenarioSuite {
  id: string
  alpha_id: string
  alpha_name: string | null
  tier: LiquidityTier
  config: Record<string, unknown>
  created_at: string
  scenarios: ScenarioResult[]
  summary: {
    finished: number
    total: number
    positive: number
    beat_benchmark: number
    median_return_pct: number | null
    worst_return_pct: number | null
    worst_drawdown_pct: number | null
    median_sharpe: number | null
  }
}

export interface BacktestResultPayload {
  job_id: string
  metrics: Record<string, unknown>
  equity_curve: Record<string, unknown>[]
  turnover_history: Record<string, unknown>[]
  turnover_pct_history?: Record<string, unknown>[]
  benchmark?: BacktestBenchmarkPayload | null
  target_history?: BacktestTargetHistoryRow[] | unknown[]
  group_exposure_history?: BacktestGroupExposureRow[]
  exposure_history?: Record<string, unknown>[]
  trade_events?: BacktestTradeEvent[] | Record<string, unknown>[]
  delisted_exits?: BacktestTradeEvent[]
  return_quantiles?: Record<string, unknown>
  tearsheet_summary?: Record<string, unknown>
  ff_single_factor?: Record<string, unknown>
  yearly_returns?: YearlyReturn[]
  /** Only for models trained in the model lab. */
  training?: TrainingReport
  cost_sensitivity?: CostScenario[]
}

export interface DataSummaryRequest extends FinTsRequest {
  columns?: string[] | null
}

export interface TickerNanRow {
  ticker: string
  nan_counts: Record<string, number>
}

export interface TickerRiskRow {
  ticker: string
  return_pct: number | null
  log_return_pct?: number | null
  risk_ann_pct: number | null
  sharpe: number | null
  sortino: number | null
}

export interface DataSummaryResponse {
  tickers: string[]
  columns_used: string[]
  nan_counts: TickerNanRow[]
  per_ticker_metrics: TickerRiskRow[]
  bar_unit: string
  bar_step: number
  periods_per_year: number
}

export type DashboardBucketGranularity = 'day' | 'week' | 'month'

export type DashboardBucketParam = 'auto' | DashboardBucketGranularity

export interface DashboardBucketMeta {
  index: number
  start: string
  end: string
}

export interface TickerDashboardRow extends TickerRiskRow {
  first_ts: string | null
  last_ts: string | null
  raw_bar_count: number
  completeness_pct: number
  longest_run_buckets: number
  coverage: number[]
}

export interface ClassificationLabelCount {
  label: string
  count: number
}

export interface DataDashboardResponse {
  interval: string
  source: string
  bucket_granularity: DashboardBucketGranularity
  bucket_auto_subsampled: boolean
  reference_start: string
  reference_end: string
  bucket_count: number
  ticker_count: number
  truncated: boolean
  aggregate_mean_completeness_pct: number
  aggregate_median_completeness_pct: number
  completeness_histogram: number[]
  buckets: DashboardBucketMeta[]
  tickers: TickerDashboardRow[]
  per_ticker_metrics: TickerRiskRow[]
  bar_unit: string
  bar_step: number
  periods_per_year: number
  max_buckets: number
  sector_counts: ClassificationLabelCount[]
  industry_counts: ClassificationLabelCount[]
}

export type HealthComponentStatus = 'ok' | 'error' | 'skipped'

export type OverallHealthStatus = 'ok' | 'degraded' | 'error'

export interface HealthCheckItem {
  status: HealthComponentStatus
  latency_ms: number
}

export interface HealthResponse {
  status: OverallHealthStatus
  backend: HealthCheckItem
  database: HealthCheckItem
  alpaca: HealthCheckItem
}

function isCoreHealthCheckItem(v: unknown): v is HealthCheckItem {
  if (v === null || typeof v !== 'object') return false
  const h = v as Record<string, unknown>
  return (
    (h.status === 'ok' || h.status === 'error') &&
    typeof h.latency_ms === 'number'
  )
}

function isAlpacaHealthField(v: unknown): v is HealthCheckItem {
  if (v === null || typeof v !== 'object') return false
  const h = v as Record<string, unknown>
  return (
    (h.status === 'ok' || h.status === 'error' || h.status === 'skipped') &&
    typeof h.latency_ms === 'number'
  )
}

/** True when the JSON body matches {@link HealthResponse} (avoids crashes on HTML/plaintext/wrong API). */
export function isHealthResponse(x: unknown): x is HealthResponse {
  if (x === null || typeof x !== 'object') return false
  const o = x as Record<string, unknown>
  const s = o.status
  if (s !== 'ok' && s !== 'degraded' && s !== 'error') return false
  return (
    isCoreHealthCheckItem(o.backend) &&
    isCoreHealthCheckItem(o.database) &&
    isAlpacaHealthField(o.alpaca)
  )
}

export type TunableValueSource = 'database' | 'environment'

export interface AppSettingsEnvironment {
  database_configured: boolean
  alpaca_enabled: boolean
  ollama_host_configured: boolean
  admin_write_configured: boolean
}

/** Effective operator tunables (env merged with optional DB overlay). */
export interface AppRuntimeTunables {
  worker_poll_interval_seconds: number
  backtest_timeout_seconds: number
  max_target_history_points: number
  max_group_exposure_history_points: number
  max_exposure_history_points: number
  max_trade_events: number
  ollama_timeout_seconds: number
  ollama_model: string
}

export type AppTunableSources = { [K in keyof AppRuntimeTunables]: TunableValueSource }

export interface AppSettingsResponse {
  environment: AppSettingsEnvironment
  runtime: AppRuntimeTunables
  sources: AppTunableSources
}

/** ``GET /settings/market-clock`` — server wall clocks and US RTH gate. */
export interface MarketClockResponse {
  utc_iso: string
  us_line: string
  in_line: string
  us_listed_rth_open: boolean
}

export type AppRuntimeTunableKey = keyof AppRuntimeTunables

export const APP_RUNTIME_TUNABLE_KEYS = [
  'worker_poll_interval_seconds',
  'backtest_timeout_seconds',
  'max_target_history_points',
  'max_group_exposure_history_points',
  'max_exposure_history_points',
  'max_trade_events',
  'ollama_timeout_seconds',
  'ollama_model',
] as const satisfies readonly AppRuntimeTunableKey[]


export type MoversKind = 'gainers' | 'losers' | 'active'

export interface OhlcvProvenance {
  read_path: 'timescale' | 'live_fetch'
  upstream_source_id: string
  route_rule_id?: string | null
  attempted_sources?: string[] | null
  partial_coverage?: boolean | null
}

export interface MarketSnapshotRow {
  symbol: string
  last: number | null
  pct_change_1d: number | null
  volume: number | null
  sparkline_close: number[]
  provenance?: OhlcvProvenance | null
}

export interface MarketSnapshotResponse {
  rows: MarketSnapshotRow[]
}

export interface MarketMoverRow {
  ticker: string
  price: number | null
  pct_change: number | null
  volume: number | null
}

export interface MarketMoversResponse {
  kind: MoversKind
  rows: MarketMoverRow[]
}

export interface MarketHeadlineItem {
  title: string
  publisher?: string | null
  link?: string | null
  published_at?: string | null
}

export interface MarketHeadlinesResponse {
  headlines: MarketHeadlineItem[]
}

export interface InstrumentSearchQuote {
  symbol: string
  shortname?: string | null
  longname?: string | null
  exchange?: string | null
  quote_type?: string | null
}

export interface InstrumentSearchNewsItem {
  title: string
  link?: string | null
  publisher?: string | null
}

export interface InstrumentNavLink {
  title: string
  url: string
}

export interface InstrumentSearchResponse {
  quotes: InstrumentSearchQuote[]
  /** May be empty when news is not wired (Alpaca-era search). */
  news?: InstrumentSearchNewsItem[]
  /** May be empty when nav links are not wired. */
  nav_links?: InstrumentNavLink[]
}

export interface InstrumentTickerNewsItem {
  title: string
  link?: string | null
  publisher?: string | null
  published_at?: string | null
  story_id?: string | null
  content_type?: string | null
  summary?: string | null
  description?: string | null
  provider_url?: string | null
  provider_source_id?: string | null
  canonical_site?: string | null
  canonical_region?: string | null
  canonical_lang?: string | null
  is_hosted?: boolean | null
  thumbnail_url?: string | null
  editors_pick?: boolean | null
  is_premium_news?: boolean | null
  is_premium_free_news?: boolean | null
}

export interface InstrumentTickerNewsResponse {
  symbol: string
  news: InstrumentTickerNewsItem[]
}

export interface OhlcvBar {
  time: string
  open: number
  high: number
  low: number
  close: number
  volume?: number | null
}

export interface InstrumentOhlcvResponse {
  symbol: string
  interval: string
  period: string
  bars: OhlcvBar[]
  provenance?: OhlcvProvenance | null
}

export type InstrumentKind =
  | 'equity'
  | 'etf'
  | 'mutualfund'
  | 'option'
  | 'index'
  | 'currency'
  | 'future'
  | 'crypto'
  | 'structured'
  | 'unknown'

/** Hosted live runner (proxied by the local API under ``/live``). */
export type LiveKillLevel = 'halt' | 'cancel' | 'flatten'

export interface LiveControl {
  state: 'armed' | 'halted'
  level: LiveKillLevel | null
  reason: string | null
  actor: string | null
  updated_at: string | null
}

export interface LivePosition {
  symbol: string
  qty: number
  market_value: number
  current_price: number
  avg_entry_price: number
}

export interface LiveOrder {
  client_order_id: string
  alpaca_id: string
  symbol: string
  side: string
  qty: number
  status: string
  filled_qty: number
  filled_avg_price: number | null
  time_in_force: string
}

export interface LiveSleeve {
  id: string
  version_id: string
  name: string
  execution_mode: ExecutionMode
  /** False when the strategy also sells short. */
  long_only: boolean
  n_tickers: number
  weight: number
  status: 'active' | 'paused' | 'draining' | 'retired'
  ramp_days: number
  runs_completed: number
  positions: Record<string, number>
  market_value: number
}

export interface LiveRun {
  id: string
  book_id: string
  mode: ExecutionMode
  session_date: string
  signal_date: string
  status: string
  error: string | null
  equity: number | null
  detail: Record<string, unknown>
  created_at: string | null
}

export interface LiveTrade {
  id: string
  filled_at: string
  symbol: string
  side: string
  qty: number
  price: number
  /** Null for trades that no run placed (manual trades, kill-switch flatten). */
  client_order_id: string | null
  slippage_bps: number | null
}

export interface LiveTradeLog {
  trades: LiveTrade[]
  mismatches: { client_order_id: string; symbol: string; recorded_qty: number; alpaca_qty: number }[]
}

export interface LiveBook {
  id: string
  name: string
  status: 'active' | 'inactive'
  capital_fraction: number
  risk_config: Record<string, unknown>
  hwm_equity: number | null
  last_equity: number | null
  sleeves: LiveSleeve[]
  last_run: LiveRun | null
}

export interface LiveStatus {
  hosted_reachable: boolean
  hosted_error?: string
  broker_error?: string
  server_time?: string
  control?: LiveControl
  heartbeat?: { last_tick_at: string | null; last_result: string | null; age_seconds: number | null }
  clock?: { timestamp: string; is_open: boolean; next_open: string; next_close: string } | null
  account?: {
    equity: number
    last_equity: number
    cash: number
    buying_power: number
    trading_blocked: boolean
    status: string
  } | null
  positions?: LivePosition[]
  open_orders?: LiveOrder[]
  books?: LiveBook[]
  mismatches?: Record<string, { ledger: number; broker: number }>
  untracked_positions?: LivePosition[]
  errors?: string[]
}

export interface LiveKillResult {
  route?: 'hosted' | 'direct_alpaca'
  level: LiveKillLevel
  flag_set?: boolean
  orders_cancelled?: number
  positions_closed?: number
  hosted_error?: string
  warning?: string
  broker_error?: string
}

export interface LiveRunDetail extends LiveRun {
  targets: { sleeve_id: string; symbol: string; target_usd: number; target_shares: number; prev_shares: number }[]
  orders: {
    client_order_id: string
    symbol: string
    side: string
    qty: number
    status: string
    filled_qty: number
    filled_avg_price: number | null
    error: string | null
  }[]
}

export interface LiveDeployBody {
  alpha_id: string
  universe_id?: string
  lookback_days?: number
  constraints?: ConstraintsConfig
  book_id?: string
  weight?: number
  ramp_days?: number
}

export type IngestJobStatus = 'queued' | 'running' | 'succeeded' | 'failed'

/** Download / ingest job (``GET /downloads``); dates are inclusive YYYY-MM-DD. */
export interface IngestJobOut {
  id: string
  status: IngestJobStatus
  tickers: string[]
  start: string
  end: string
  feed: string
  dataset: BarDataset
  phase: string
  total_symbols: number
  done_symbols: number
  bars_written: number
  error_message?: string | null
  created_at: string
  started_at?: string | null
  finished_at?: string | null
}

export interface DownloadCreate {
  tickers: string[]
  start: string
  end: string
  dataset?: BarDataset
}

/** ``fields`` of a ``DATA_INCOMPLETE`` error: the download that fills every gap. */
export interface DataIncompleteFields extends DownloadCreate {
  missing: Record<string, [string, string][]>
}

export type NetworkSpec =
  | { kind: 'linear' }
  | { kind: 'mlp'; hidden: number[]; dropout: number }
  | { kind: 'gru'; hidden: number; lookback: number; dropout: number }
  | { kind: 'attention'; width: number; heads: number; dropout: number }

export interface ModelDataset {
  tier: LiquidityTier | null
  index: string | null
  universe_id: string | null
  features: string[]
  scaling: 'rank' | 'zscore' | 'none'
  horizon: number
  neutral: boolean
  first_test: string
  valid_days: number
}

export interface ModelTraining {
  epochs: number
  patience: number
  learning_rate: number
  weight_decay: number
  seeds: number
}

export interface ModelPortfolio {
  long_only: boolean
  max_weight: number
  cost: number
}

/** Every network is trained with every loss on the same dataset. */
export interface Experiment {
  name: string
  notes: string | null
  dataset: ModelDataset
  networks: NetworkSpec[]
  losses: string[]
  training: ModelTraining
  portfolio: ModelPortfolio
}

export interface LossInfo {
  name: string
  label: string
  description: string
  portfolio: boolean
}

export interface ModelCatalog {
  features: { name: string; label: string; group: string }[]
  losses: LossInfo[]
  networks: { kind: NetworkSpec['kind']; description: string; defaults: NetworkSpec }[]
  defaults: Experiment
  max_models: number
}

export interface ModelSummary {
  ic?: number | null
  ic_t?: number | null
  accuracy?: number | null
  test_loss?: number
  valid_loss?: number
  parameters?: number
  equal_weight_sharpe?: number
  sharpe_ratio?: number
  cagr_pct?: number
  max_drawdown_pct?: number
  excess_return_pct?: number
}

export interface TrainedModel {
  id: string
  network: string
  loss: string
  status: BacktestJobStatus
  error_message: string | null
  summary: ModelSummary | null
  started_at: string | null
  finished_at: string | null
}

export interface ExperimentOut {
  id: string
  experiment: Experiment
  created_at: string
  trials: TrainedModel[]
  /** t the best model must exceed to be unlikely from luck alone. */
  chance_t: number
}

export interface TrainingPeriod {
  start: string
  end: string
  samples: number
}

export interface TrainingFold {
  label: string
  train: TrainingPeriod
  valid: TrainingPeriod
  test: TrainingPeriod
  networks: { train: number[]; valid: number[]; best_epoch: number; untrained: number; test: number }[]
  valid_loss: number
  test_loss: number
  ic: number | null
  ic_t: number | null
  accuracy: number | null
}

export interface TrainingReport {
  settings: Record<string, unknown>
  architecture: { text: string; parameters: number }
  dataset: {
    start: string
    end: string
    stocks: number
    stocks_per_day: number
    samples: number
    features: { name: string; coverage: number; ic_drop: number }[]
  }
  folds: TrainingFold[]
  test_loss: number
  valid_loss: number
  equal_weight: { annual_return_pct: number; sharpe_ratio: number }
  ic: number | null
  ic_t: number | null
  accuracy: number | null
}
