import { describe, expect, it } from 'vitest'
import { describeFit, fmtUsd, summarizeHoldings } from './liveAccount'

const pos = (symbol: string, qty: number, price: number, entry: number) => ({
  symbol,
  qty,
  market_value: qty * price,
  current_price: price,
  avg_entry_price: entry,
})

describe('summarizeHoldings', () => {
  it('computes cost, gain and totals, largest holding first', () => {
    const s = summarizeHoldings([pos('A', 1, 9, 10), pos('B', 2, 30, 25)])
    expect(s.holdings.map((h) => [h.symbol, h.cost, h.gain])).toEqual([
      ['B', 50, 10],
      ['A', 10, -1],
    ])
    expect([s.invested, s.gain]).toEqual([69, 9])
  })

  it('gains on a short position when the price falls', () => {
    const s = summarizeHoldings([pos('S', -2, 8, 10), pos('L', 1, 5, 5)])
    expect([s.invested, s.short, s.gain]).toEqual([5, 16, 4])
  })

  it('is zero without holdings', () => {
    expect(summarizeHoldings([])).toEqual({ holdings: [], invested: 0, short: 0, gain: 0 })
  })
})

it('describes the fit of a run only when it was recorded', () => {
  const position_fit = { names_wanted: 48, names_held: 31, usd_wanted: 7000, usd_held: 6580, tracking_error: 0.0206 }
  expect(describeFit({ position_fit })).toBe(
    'Whole-share positions: 31 of 48 stocks, $6,580 of $7,000. Expected tracking error 2.1% a year.',
  )
  expect(describeFit({ position_fit: {} })).toBeNull()
  expect(describeFit(undefined)).toBeNull()
})

it('formats dollars with the requested cents', () => {
  expect(fmtUsd(99311.45, 2)).toBe('$99,311.45')
  expect(fmtUsd(-6.4, 2)).toBe('-$6.40')
  expect(fmtUsd(null)).toBe('—')
})
