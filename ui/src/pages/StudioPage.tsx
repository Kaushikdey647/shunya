import { Anchor, Badge, Code, Stack, Table, Text, Title } from '@mantine/core'
import { Link } from 'react-router-dom'
import ApiErrorAlert from '../components/ApiErrorAlert'
import PageScaffold from '../components/PageScaffold'
import { useAlgorithms } from '../hooks/useAlgorithms'
import { useMantineTableDensity } from '../hooks/useMantineTableDensity'

/** Algorithm files found in the algorithms folder. */
export default function StudioPage() {
  const density = useMantineTableDensity()
  const q = useAlgorithms()
  const rows = q.data?.algorithms ?? []

  return (
    <PageScaffold>
      <Title order={1}>Studio</Title>
      {q.data && (
        <Text c="dimmed" size="sm">
          Algorithms are Python files in <Code>{q.data.folder}</Code>. Copy <Code>_template.py</Code> to a new name to
          start one; it appears here within a few seconds.
        </Text>
      )}
      <ApiErrorAlert error={q.error} />
      {q.isLoading && (
        <Text c="dimmed" size="sm">
          Loading…
        </Text>
      )}
      {q.data && rows.length === 0 && (
        <Text c="dimmed" size="sm">
          No file in the folder defines <Code>alpha(ctx)</Code> yet.
        </Text>
      )}
      {rows.length > 0 && (
        <Table.ScrollContainer minWidth={640}>
          <Table {...density} striped highlightOnHover>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Algorithm</Table.Th>
                <Table.Th>Status</Table.Th>
                <Table.Th>Trades at</Table.Th>
                <Table.Th>Positions</Table.Th>
                <Table.Th>Changed</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {rows.map((a) => (
                <Table.Tr key={a.file}>
                  <Table.Td>
                    <Stack gap={0}>
                      {a.id ? (
                        <Anchor component={Link} to={`/studio/${encodeURIComponent(a.id)}`}>
                          {a.name}
                        </Anchor>
                      ) : (
                        <Text size="sm">{a.file}</Text>
                      )}
                      <Text size="xs" c={a.error ? 'red' : 'dimmed'}>
                        {a.error ?? a.description?.split('\n')[0]}
                      </Text>
                    </Stack>
                  </Table.Td>
                  <Table.Td>
                    {a.error ? (
                      <Badge color="red" variant="light">
                        Error
                      </Badge>
                    ) : a.backtest ? (
                      <Badge color="green" variant="light">
                        Ready
                      </Badge>
                    ) : (
                      <Badge color="gray" variant="light">
                        No BACKTEST settings
                      </Badge>
                    )}
                  </Table.Td>
                  <Table.Td>
                    {a.error ? '' : a.finstrat_config.execution_mode === 'close' ? 'Close auction' : 'Open auction'}
                  </Table.Td>
                  <Table.Td>{a.error ? '' : a.finstrat_config.long_only ? 'Buy only' : 'Buys and shorts'}</Table.Td>
                  <Table.Td>{a.updated_at ? new Date(a.updated_at).toLocaleString() : ''}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Table.ScrollContainer>
      )}
    </PageScaffold>
  )
}
