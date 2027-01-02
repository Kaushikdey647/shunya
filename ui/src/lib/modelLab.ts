import type { Experiment, ModelDataset, ModelSummary, NetworkSpec, TrainingFold } from '../api/types'

/** Names of experiments in job lists start with this (see api/repositories/experiments.py). */
export const MODEL_LAB_PREFIX = 'Model lab: '

export const TIER_LABELS = {
  top100: 'Top 100 most traded',
  top200: 'Top 200 most traded',
  top500: 'Top 500 most traded',
  top1000: 'Top 1,000 most traded',
} as const

export type MetricKey = 'sharpe_ratio' | 'ic' | 'ic_t' | 'accuracy' | 'cagr_pct' | 'excess_return_pct' | 'max_drawdown_pct'

/** Metrics that mean the same for every loss, so models can be compared by them. */
export const METRICS: { value: MetricKey; label: string; format: (v: number) => string; lowerIsBetter?: boolean }[] = [
  { value: 'sharpe_ratio', label: 'Sharpe', format: (v) => v.toFixed(2) },
  { value: 'ic', label: 'IC', format: (v) => v.toFixed(3) },
  { value: 'ic_t', label: 'IC t', format: (v) => v.toFixed(1) },
  { value: 'accuracy', label: 'Accuracy', format: (v) => `${(v * 100).toFixed(1)}%` },
  { value: 'cagr_pct', label: 'Return per year', format: (v) => `${v.toFixed(1)}%` },
  { value: 'excess_return_pct', label: 'Total return minus SPY', format: (v) => `${v.toFixed(0)}%` },
  { value: 'max_drawdown_pct', label: 'Max drawdown', format: (v) => `${v.toFixed(1)}%`, lowerIsBetter: true },
]

export function metricText(key: MetricKey, summary: ModelSummary | null | undefined): string {
  const v = summary?.[key]
  return v == null || !Number.isFinite(v) ? '–' : METRICS.find((m) => m.value === key)!.format(v)
}

/** 0 for the worst and 1 for the best of the finished models; null without a value or without anything to compare. */
export function relative(
  value: number | null | undefined,
  all: (number | null | undefined)[],
  lowerIsBetter = false,
): number | null {
  const known = all.filter((v): v is number => v != null && Number.isFinite(v))
  const low = Math.min(...known)
  const high = Math.max(...known)
  if (value == null || !Number.isFinite(value) || high === low) return null
  return lowerIsBetter ? (high - value) / (high - low) : (value - low) / (high - low)
}

/** Layer sizes typed as "32, 16"; null when it is not a list of whole numbers from 1 to 256. */
export function parseLayers(text: string): number[] | null {
  const sizes = text.split(/[\s,]+/).filter(Boolean).map(Number)
  const ok = sizes.length >= 1 && sizes.length <= 5 && sizes.every((n) => Number.isInteger(n) && n >= 1 && n <= 256)
  return ok ? sizes : null
}

/** Why the experiment cannot start, or null. The API checks again. */
export function problem(e: Experiment, maxModels: number): string | null {
  if (!e.name.trim()) return 'Give the experiment a name.'
  if (e.dataset.features.length === 0) return 'Choose at least one feature.'
  if (e.networks.length === 0) return 'Add at least one network.'
  if (e.losses.length === 0) return 'Choose at least one loss.'
  if (new Set(e.networks.map((n) => JSON.stringify(n))).size < e.networks.length) return 'Two networks are the same.'
  if (e.networks.some((n) => n.kind === 'mlp' && n.hidden.length === 0)) return 'MLP layers must look like 32, 16.'
  if (e.networks.some((n) => n.kind === 'attention' && n.width % n.heads !== 0))
    return 'Attention units must be a multiple of the heads.'
  if (e.networks.length * e.losses.length > maxModels) return `At most ${maxModels} models at once.`
  return null
}

export function universeLabel(d: ModelDataset): string {
  if (d.tier) return TIER_LABELS[d.tier]
  return d.index ?? 'Saved universe'
}

export const NETWORK_NAMES: Record<NetworkSpec['kind'], string> = {
  linear: 'Linear',
  mlp: 'MLP',
  gru: 'GRU',
  attention: 'Attention',
}

/** Mean loss per pass over the networks that were still training; they stop at different times. */
export function lossCurve(fold: TrainingFold): { epoch: number; train: number; valid: number }[] {
  const longest = Math.max(0, ...fold.networks.map((n) => n.valid.length))
  return Array.from({ length: longest }, (_, i) => {
    const running = fold.networks.filter((n) => i < n.valid.length)
    const mean = (key: 'train' | 'valid') => running.reduce((sum, n) => sum + n[key][i]!, 0) / running.length
    return { epoch: i + 1, train: mean('train'), valid: mean('valid') }
  })
}
