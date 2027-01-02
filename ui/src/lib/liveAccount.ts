import type { LivePosition } from '../api/types'

export function fmtUsd(n: number | null | undefined, digits = 0): string {
  if (n == null || !Number.isFinite(n)) return '—'
  return n.toLocaleString('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

/** Cost of the fills against the signal price; positive is worse. */
export function fmtBps(v: number | null | undefined): string {
  return v == null ? '—' : `${v.toFixed(1)} bps`
}

interface PositionFit {
  names_wanted: number
  names_held: number
  usd_wanted: number
  usd_held: number
  tracking_error: number
}

/** How closely a run's whole shares follow the ideal portfolio; null for runs without that record. */
export function describeFit(detail: Record<string, unknown> | undefined): string | null {
  const f = detail?.position_fit as Partial<PositionFit> | undefined
  if (f?.names_wanted == null || f.tracking_error == null) return null
  const held = `${f.names_held} of ${f.names_wanted} stocks, ${fmtUsd(f.usd_held)} of ${fmtUsd(f.usd_wanted)}`
  return `Whole-share positions: ${held}. Expected tracking error ${(100 * f.tracking_error).toFixed(1)}% a year.`
}

export interface Holding extends LivePosition {
  cost: number
  gain: number
}

/** Holdings with cost and unrealized gain, largest first, plus the value owned, the value sold short and the gain. */
export function summarizeHoldings(positions: LivePosition[]): {
  holdings: Holding[]
  invested: number
  short: number
  gain: number
} {
  const holdings = positions
    .map((p) => {
      const cost = p.qty * p.avg_entry_price
      return { ...p, cost, gain: p.market_value - cost }
    })
    .sort((a, b) => Math.abs(b.market_value) - Math.abs(a.market_value))
  return {
    holdings,
    invested: holdings.reduce((s, h) => s + Math.max(h.market_value, 0), 0),
    short: holdings.reduce((s, h) => s + Math.max(-h.market_value, 0), 0),
    gain: holdings.reduce((s, h) => s + h.gain, 0),
  }
}
