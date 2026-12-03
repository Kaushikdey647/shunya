/**
 * Compact display for large financial / market numbers (reduces raw digit fatigue).
 */

/** USD with compact notation for large magnitudes (e.g. $39.32B). */
export function formatUsdCompact(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return '—'
  return new Intl.NumberFormat(undefined, {
    style: 'currency',
    currency: 'USD',
    notation: 'compact',
    maximumFractionDigits: 2,
  }).format(n)
}
