import { describe, expect, it } from 'vitest'
import { APP_TICKER_SEARCH_ROOT, isInsideAppTickerSearch } from './domGuards'

describe('isInsideAppTickerSearch', () => {
  it('returns true inside ticker root', () => {
    const root = document.createElement('div')
    root.setAttribute(APP_TICKER_SEARCH_ROOT, '')
    const input = document.createElement('input')
    root.appendChild(input)
    document.body.appendChild(root)
    expect(isInsideAppTickerSearch(input)).toBe(true)
    root.remove()
  })
})
