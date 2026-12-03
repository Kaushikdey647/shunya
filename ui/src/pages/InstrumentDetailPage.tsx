import {
  Alert,
  Anchor,
  Badge,
  Button,
  Divider,
  Group,
  Modal,
  Select,
  Stack,
  Tabs,
  Text,
  Title,
} from '@mantine/core'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import {
  addUniverseMembers,
  getInstrumentNews,
  getInstrumentOhlcv,
  listUniverses,
} from '../api/endpoints'
import ApiErrorAlert from '../components/ApiErrorAlert'
import InstrumentChart from '../components/InstrumentChart'
import InstrumentContextFeed from '../components/InstrumentContextFeed'
import PageScaffold from '../components/PageScaffold'
import WorkspaceGrid from '../components/WorkspaceGrid'
import { barTimesUtcSeconds, snapCrosshairToBarTime } from '../utils/chartBarTimes'

type Preset = { id: string; label: string; interval: string; period: string }

const TIMEFRAMES: Preset[] = [
  { id: '1d', label: '1D', interval: '5m', period: '1d' },
  { id: '5d', label: '5D', interval: '15m', period: '5d' },
  { id: '1m', label: '1M', interval: '1h', period: '1mo' },
  { id: '3m', label: '3M', interval: '1d', period: '3mo' },
  { id: '6m', label: '6M', interval: '1d', period: '6mo' },
  { id: '1y', label: '1Y', interval: '1d', period: '1y' },
  { id: '5y', label: '5Y', interval: '1wk', period: '5y' },
  { id: 'max', label: 'All', interval: '1mo', period: 'max' },
]

function normalizeSymbol(raw: string | undefined): string | null {
  if (!raw) return null
  const s = decodeURIComponent(raw).trim().toUpperCase()
  if (!/^[A-Z0-9^.-]{1,32}$/.test(s)) return null
  return s
}

export default function InstrumentDetailPage() {
  const { symbol: symbolParam } = useParams<{ symbol: string }>()
  const [searchParams] = useSearchParams()
  const qc = useQueryClient()
  const qtHint = searchParams.get('qt')
  const symbol = useMemo(() => normalizeSymbol(symbolParam), [symbolParam])
  const [mainTab, setMainTab] = useState<string>('chart')
  const [preset, setPreset] = useState<Preset>(() => TIMEFRAMES[5]!)
  const [focusBarUnix, setFocusBarUnix] = useState<number | null>(null)
  const [uniModal, setUniModal] = useState(false)
  const [univSel, setUnivSel] = useState('')

  const ohlcv = useQuery({
    queryKey: ['instrument-ohlcv', symbol, preset.interval, preset.period],
    queryFn: () =>
      getInstrumentOhlcv(symbol!, {
        interval: preset.interval,
        period: preset.period,
      }),
    enabled: symbol != null,
  })

  const newsQuery = useQuery({
    queryKey: ['instrument-news', symbol],
    queryFn: () => getInstrumentNews(symbol!),
    enabled: symbol != null,
    staleTime: 60_000,
  })

  const universesQ = useQuery({
    queryKey: ['universes', 'picker'],
    queryFn: () => listUniverses({ limit: 300, offset: 0 }),
    enabled: uniModal && symbol != null,
  })

  const addToUniverseMut = useMutation({
    mutationFn: () => {
      if (!univSel.trim()) return Promise.reject(new Error('Pick a universe.'))
      if (!symbol) return Promise.reject(new Error('Missing symbol.'))
      return addUniverseMembers(univSel.trim(), { tickers: [symbol] })
    },
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['universes'] })
      void qc.invalidateQueries({ queryKey: ['universe', univSel] })
      setUniModal(false)
      setUnivSel('')
    },
  })

  const newsRows = newsQuery.data?.news ?? []

  const barTimes = useMemo(
    () => barTimesUtcSeconds(ohlcv.data?.bars ?? []),
    [ohlcv.data?.bars],
  )

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reset when ticker changes
    setFocusBarUnix(null)
  }, [symbol])

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reset tab on navigation
    setMainTab('chart')
  }, [symbol])

  const onCrosshairBarUtc = useCallback(
    (utc: number | null) => {
      setFocusBarUnix(snapCrosshairToBarTime(utc, barTimes))
    },
    [barTimes],
  )

  if (!symbol) {
    return (
      <PageScaffold>
        <Title order={1}>Invalid symbol</Title>
        <Text c="dimmed" size="sm">
          Use a valid ticker (letters, numbers, . - ^).
        </Text>
        <Anchor component={Link} to="/search">
          Back to search
        </Anchor>
      </PageScaffold>
    )
  }

  const universeSelectData = useMemo(() => {
    const rows = universesQ.data ?? []
    return [
      { value: '', label: universesQ.isLoading ? 'Loading…' : rows.length ? 'Select…' : 'No universes' },
      ...rows.map((u) => ({
        value: u.id,
        label: `${u.name} (${u.member_count})`,
      })),
    ]
  }, [universesQ.data, universesQ.isLoading])

  return (
    <PageScaffold size="fluid" px={{ base: 'sm', md: 'md' }}>
      <Group justify="space-between" align="flex-start" wrap="wrap">
        <Stack gap={4}>
          <Group gap="sm" align="center">
            <Title order={1} ff="monospace">
              {symbol}
            </Title>
            {qtHint && (
              <Badge variant="outline" color="gray" size="xs">
                search: {qtHint}
              </Badge>
            )}
          </Group>
        </Stack>
        <Group gap="md">
          <Button variant="light" color="yellow" size="compact-sm" onClick={() => setUniModal(true)}>
            Add to universe
          </Button>
          <Anchor component={Link} to={`/search?q=${encodeURIComponent(symbol)}`} size="sm">
            Search again
          </Anchor>
        </Group>
      </Group>

      <Tabs
        value={mainTab}
        onChange={(v) => setMainTab(v ?? 'chart')}
        mt="md"
        styles={(theme) => ({
          list: {
            gap: 0,
            borderBottom: '1px solid var(--mantine-color-default-border)',
            paddingBottom: 0,
          },
          tab: {
            border: 'none',
            borderRadius: 0,
            marginBottom: -1,
            borderBottom: '2px solid transparent',
            backgroundColor: 'transparent',
            '&[data-active]': {
              borderBottomColor: theme.colors.yellow[6],
              color: theme.colors.yellow[6],
            },
          },
        })}
      >
        <Tabs.List>
          <Tabs.Tab value="chart">Chart & news</Tabs.Tab>
        </Tabs.List>

        <Tabs.Panel value="chart" pt="lg">
          <Button.Group mb="md">
            {TIMEFRAMES.map((p) => (
              <Button
                key={p.id}
                variant={p.id === preset.id ? 'filled' : 'default'}
                color={p.id === preset.id ? 'yellow' : undefined}
                size="compact-sm"
                onClick={() => {
                  setPreset(p)
                  setFocusBarUnix(null)
                }}
              >
                {p.label}
              </Button>
            ))}
          </Button.Group>
          {ohlcv.isLoading && (
            <Text c="dimmed" size="sm">
              Loading chart…
            </Text>
          )}
          <ApiErrorAlert error={ohlcv.error} />
          <ApiErrorAlert error={newsQuery.error} />
          {ohlcv.data?.storage_error && (
            <Alert color="red" variant="light">
              {ohlcv.data.storage_error}
            </Alert>
          )}
          {ohlcv.data?.storage_status === 'deferred' && ohlcv.data.storage_job_id != null && (
            <Text c="dimmed" size="sm">
              Database sync queued (job {ohlcv.data.storage_job_id}).
            </Text>
          )}
          {ohlcv.data && ohlcv.data.bars.length === 0 && !ohlcv.isLoading && (
            <Text c="dimmed" size="sm">
              No bars returned for this range.
            </Text>
          )}
          {ohlcv.data && ohlcv.data.bars.length > 0 && (
            <WorkspaceGrid
              primarySpan={8}
              primary={
                <InstrumentChart
                  bars={ohlcv.data.bars}
                  news={newsRows}
                  onCrosshairBarUtc={onCrosshairBarUtc}
                  compactNewsTooltip
                  key={`${preset.id}-${symbol}`}
                />
              }
              secondary={
                <InstrumentContextFeed
                  news={newsRows}
                  barTimes={barTimes}
                  focusBarUnix={focusBarUnix}
                />
              }
            />
          )}
        </Tabs.Panel>

      </Tabs>

      <Divider my="xl" />
      <Text size="xs" c="dimmed">
        Historical OHLCV comes from Alpaca via Timescale (SIP preferred). Algorithms and the live cron runner are
        daily-only; there is no realtime L1 stream in the UI.
      </Text>

      <Modal
        opened={uniModal}
        onClose={() => {
          setUniModal(false)
          setUnivSel('')
        }}
        title={`Add ${symbol} to universe`}
      >
        <Stack gap="md">
          <ApiErrorAlert error={addToUniverseMut.error} />
          <Select
            label="Universe"
            data={universeSelectData}
            value={univSel}
            onChange={(v) => setUnivSel(v ?? '')}
            searchable
          />
          <Button
            color="yellow"
            disabled={!univSel || addToUniverseMut.isPending}
            onClick={() => addToUniverseMut.mutate()}
          >
            {addToUniverseMut.isPending ? 'Adding…' : 'Add'}
          </Button>
        </Stack>
      </Modal>
    </PageScaffold>
  )
}
