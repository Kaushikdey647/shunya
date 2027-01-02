import { Alert, Badge, Group, Paper, ScrollArea, SimpleGrid, Stack, Table, Text, Title } from '@mantine/core'
import { useQuery } from '@tanstack/react-query'
import { getLiveTrades } from '../../api/endpoints'
import type { LiveStatus } from '../../api/types'
import { fmtBps, fmtUsd, summarizeHoldings, type Holding } from '../../lib/liveAccount'
import ApiErrorAlert from '../ApiErrorAlert'
import Stat from './Stat'

function gainColor(n: number): string | undefined {
  if (Math.abs(n) < 0.005) return undefined
  return n > 0 ? 'green' : 'red'
}

function Holdings({ holdings }: { holdings: Holding[] }) {
  return (
    <Stack gap="sm">
      <Title order={5}>Holdings</Title>
      {holdings.length === 0 ? (
        <Text c="dimmed">Nothing held.</Text>
      ) : (
        <ScrollArea>
          <Table striped>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Symbol</Table.Th>
                <Table.Th>Shares</Table.Th>
                <Table.Th>Avg cost</Table.Th>
                <Table.Th>Price now</Table.Th>
                <Table.Th>Paid</Table.Th>
                <Table.Th>Worth now</Table.Th>
                <Table.Th>Gain / loss</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {holdings.map((h) => (
                <Table.Tr key={h.symbol}>
                  <Table.Td>
                    {h.symbol}{' '}
                    {h.qty < 0 && (
                      <Badge color="orange" variant="light">
                        Short
                      </Badge>
                    )}
                  </Table.Td>
                  <Table.Td>{h.qty}</Table.Td>
                  <Table.Td ff="monospace">{fmtUsd(h.avg_entry_price, 2)}</Table.Td>
                  <Table.Td ff="monospace">{fmtUsd(h.current_price, 2)}</Table.Td>
                  <Table.Td ff="monospace">{fmtUsd(h.cost, 2)}</Table.Td>
                  <Table.Td ff="monospace">{fmtUsd(h.market_value, 2)}</Table.Td>
                  <Table.Td ff="monospace">
                    <Text span inherit c={gainColor(h.gain)}>
                      {fmtUsd(h.gain, 2)}
                    </Text>
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </ScrollArea>
      )}
    </Stack>
  )
}

/** Every fill Alpaca reported, with the check against our own order records. */
function Trades({ token, pollMs }: { token: string; pollMs: number }) {
  const q = useQuery({
    queryKey: ['liveTrades', token],
    queryFn: () => getLiveTrades(token),
    refetchInterval: pollMs,
  })
  return (
      <Stack gap="sm">
        <Group justify="space-between">
          <Title order={5}>Trades</Title>
          {q.data && (
            <Badge color={q.data.mismatches.length ? 'red' : 'green'}>
              {q.data.mismatches.length ? `${q.data.mismatches.length} differ from Alpaca` : 'Matches Alpaca'}
            </Badge>
          )}
        </Group>
        <ApiErrorAlert error={q.error} />
        {q.data?.mismatches.map((m) => (
          <Alert key={m.client_order_id} color="red">
            {m.symbol} ({m.client_order_id}): we recorded {m.recorded_qty}, Alpaca filled {m.alpaca_qty}.
          </Alert>
        ))}
        {q.data?.trades.length === 0 && <Text c="dimmed">No trades yet.</Text>}
        {q.data && q.data.trades.length > 0 && (
          <ScrollArea>
            <Table striped>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Time (New York)</Table.Th>
                  <Table.Th>Symbol</Table.Th>
                  <Table.Th>Side</Table.Th>
                  <Table.Th>Qty</Table.Th>
                  <Table.Th>Price</Table.Th>
                  <Table.Th>Amount</Table.Th>
                  <Table.Th>Slippage</Table.Th>
                  <Table.Th>Order</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {q.data.trades.map((t) => (
                  <Table.Tr key={t.id}>
                    <Table.Td>{new Date(t.filled_at).toLocaleString('en-US', { timeZone: 'America/New_York' })}</Table.Td>
                    <Table.Td>{t.symbol}</Table.Td>
                    <Table.Td>{t.side}</Table.Td>
                    <Table.Td>{t.qty}</Table.Td>
                    <Table.Td ff="monospace">{fmtUsd(t.price, 2)}</Table.Td>
                    <Table.Td ff="monospace">{fmtUsd(t.qty * t.price, 2)}</Table.Td>
                    <Table.Td>{fmtBps(t.slippage_bps)}</Table.Td>
                    <Table.Td>{t.client_order_id ?? <Badge color="orange">Not placed by Shunya</Badge>}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </ScrollArea>
        )}
      </Stack>
  )
}

/** The Alpaca account in one place: money, holdings and every trade. */
export default function AlpacaAccountPanel({ token, status, pollMs }: { token: string; status: LiveStatus; pollMs: number }) {
  const { account, positions } = status
  const { holdings, invested, short, gain } = summarizeHoldings(positions ?? [])
  return (
    <Paper withBorder p="md" radius="md">
      <Stack gap="lg">
        <Title order={4}>Alpaca account</Title>
        <SimpleGrid cols={{ base: 2, md: 5 }} spacing="sm">
          <Stat label="Total value" value={fmtUsd(account?.equity, 2)} />
          <Stat label="Cash available" value={fmtUsd(account?.cash, 2)} />
          <Stat label="In stocks" value={fmtUsd(invested, 2)} />
          {short > 0 && <Stat label="Sold short" value={fmtUsd(short, 2)} />}
          <Stat label="Gain / loss on holdings" value={fmtUsd(gain, 2)} color={gainColor(gain)} />
          <Stat label="Buying power (with margin)" value={fmtUsd(account?.buying_power, 2)} />
        </SimpleGrid>
        <Holdings holdings={holdings} />
        {status.hosted_reachable && <Trades token={token} pollMs={pollMs} />}
      </Stack>
    </Paper>
  )
}
