import { MantineProvider } from '@mantine/core'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from '../api/client'
import * as endpoints from '../api/endpoints'
import { dataIncompleteFields } from '../api/dataIncomplete'
import DataIncompletePrompt from './DataIncompletePrompt'

const fields = {
  tickers: ['AAPL'],
  start: '2024-01-02',
  end: '2024-01-31',
  missing: { AAPL: [['2024-01-02', '2024-01-31']] },
}
const incomplete = new ApiError('incomplete', 409, { detail: { code: 'DATA_INCOMPLETE', fields } }, 'DATA_INCOMPLETE')

function renderPrompt(error: unknown) {
  return render(
    <MantineProvider>
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={['/instruments/AAPL']}>
          <Routes>
            <Route path="/instruments/:symbol" element={<DataIncompletePrompt error={error} />} />
            <Route path="/downloads" element={<div>downloads page</div>} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>
    </MantineProvider>,
  )
}

// jsdom lacks matchMedia, which Mantine reads for the color scheme and reduced motion.
window.matchMedia ??= ((query: string) => ({
  matches: false,
  media: query,
  onchange: null,
  addEventListener: () => {},
  removeEventListener: () => {},
  addListener: () => {},
  removeListener: () => {},
  dispatchEvent: () => false,
})) as typeof window.matchMedia

afterEach(() => vi.restoreAllMocks())

describe('dataIncompleteFields', () => {
  it('extracts fields only for DATA_INCOMPLETE', () => {
    expect(dataIncompleteFields(incomplete)).toEqual(fields)
    expect(dataIncompleteFields(new ApiError('x', 400, {}, 'VALIDATION_ERROR'))).toBeNull()
    expect(dataIncompleteFields(new Error('x'))).toBeNull()
  })
})

describe('DataIncompletePrompt', () => {
  it('queues the download and navigates to /downloads', async () => {
    const spy = vi.spyOn(endpoints, 'startDownload').mockResolvedValue({} as never)
    renderPrompt(incomplete)
    fireEvent.click(await screen.findByRole('button', { name: 'Download' }))
    await waitFor(() => expect(screen.getByText('downloads page')).toBeInTheDocument())
    expect(spy).toHaveBeenCalledWith({ tickers: ['AAPL'], start: '2024-01-02', end: '2024-01-31' })
  })

  it('renders nothing for other errors', () => {
    renderPrompt(new ApiError('x', 400, {}, 'VALIDATION_ERROR'))
    expect(screen.queryByRole('button', { name: 'Download' })).toBeNull()
  })
})
