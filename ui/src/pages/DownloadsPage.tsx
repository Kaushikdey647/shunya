import { Badge, Progress, Stack, Table, Text, Title } from '@mantine/core'
import { useQuery } from '@tanstack/react-query'
import { listDownloads } from '../api/endpoints'
import type { IngestJobStatus } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import PageScaffold from '../components/PageScaffold'
import { useMantineTableDensity } from '../hooks/useMantineTableDensity'
import { jobPercent } from '../lib/downloadProgress'

const STATUS_COLOR: Record<IngestJobStatus, string> = {
  queued: 'gray',
  running: 'yellow',
  succeeded: 'teal',
  failed: 'red',
}

const PHASE_LABEL: Record<string, string> = {
  queued: 'Waiting',
  calendar: 'Calendar',
  bars: 'Daily bars',
  corporate_actions: 'Corporate actions',
  done: 'Done',
}

function tickersLabel(tickers: string[]): string {
  return tickers.length <= 4 ? tickers.join(', ') : `${tickers.slice(0, 4).join(', ')} +${tickers.length - 4}`
}

export default function DownloadsPage() {
  const density = useMantineTableDensity()
  const q = useQuery({
    queryKey: ['downloads'],
    queryFn: () => listDownloads(),
    refetchInterval: (query) =>
      query.state.data?.some((j) => j.status === 'queued' || j.status === 'running') ? 2000 : false,
  })
  const jobs = q.data ?? []

  return (
    <PageScaffold>
      <Title order={1} m={0}>
        Downloads
      </Title>
      <Text size="sm" c="dimmed">
        Alpaca daily bars and corporate actions ingested into Timescale. Jobs run one at a time.
      </Text>
      <ApiErrorAlert error={q.error} />
      {q.isSuccess && jobs.length === 0 ? <Text size="sm">No downloads yet.</Text> : null}
      {jobs.length > 0 ? (
        <Table {...density} striped>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Tickers</Table.Th>
              <Table.Th>Range</Table.Th>
              <Table.Th>Status</Table.Th>
              <Table.Th w="35%">Progress</Table.Th>
              <Table.Th>Bars</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {jobs.map((j) => {
              const pct = jobPercent(j)
              return (
                <Table.Tr key={j.id}>
                  <Table.Td title={j.tickers.join(', ')}>{tickersLabel(j.tickers)}</Table.Td>
                  <Table.Td>
                    {j.start} to {j.end}
                  </Table.Td>
                  <Table.Td>
                    <Badge color={STATUS_COLOR[j.status]} variant="light">
                      {j.status}
                    </Badge>
                  </Table.Td>
                  <Table.Td>
                    <Stack gap={4}>
                      <Progress
                        value={pct}
                        color={STATUS_COLOR[j.status]}
                        animated={j.status === 'running'}
                        aria-label={`Download progress ${pct}%`}
                      />
                      <Text size="xs" c="dimmed">
                        {PHASE_LABEL[j.phase] ?? j.phase} · {j.done_symbols}/{j.total_symbols} symbols · {pct}%
                      </Text>
                      {j.error_message ? (
                        <Text size="xs" c="red">
                          {j.error_message}
                        </Text>
                      ) : null}
                    </Stack>
                  </Table.Td>
                  <Table.Td>{j.bars_written.toLocaleString()}</Table.Td>
                </Table.Tr>
              )
            })}
          </Table.Tbody>
        </Table>
      ) : null}
    </PageScaffold>
  )
}
