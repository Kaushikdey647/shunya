import { Anchor, Button, Group, Table, Text, Title } from '@mantine/core'
import { Link } from 'react-router-dom'
import type { ExperimentOut, TrainedModel } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import PageScaffold from '../components/PageScaffold'
import { useExperiments, useModelCatalog } from '../hooks/useExperiments'
import { useMantineTableDensity } from '../hooks/useMantineTableDensity'
import { metricText, universeLabel } from '../lib/modelLab'

/** The finished model with the highest Sharpe. */
function best(e: ExperimentOut): TrainedModel | undefined {
  return e.trials
    .filter((t) => t.summary?.sharpe_ratio != null)
    .sort((a, b) => b.summary!.sharpe_ratio! - a.summary!.sharpe_ratio!)[0]
}

/** Every experiment with its best model. */
export default function ModelsPage() {
  const density = useMantineTableDensity()
  const q = useExperiments()
  const catalog = useModelCatalog()
  const loss = (name: string) => catalog.data?.losses.find((l) => l.name === name)?.label ?? name
  return (
    <PageScaffold>
      <Group justify="space-between">
        <Title order={1}>Models</Title>
        <Button component={Link} to="/models/new" color="yellow">
          New experiment
        </Button>
      </Group>
      <Text c="dimmed" size="sm">
        An experiment trains several networks with several loss functions on the same data. Every model is scored only on
        years it was not trained on.
      </Text>
      <ApiErrorAlert error={q.error} />
      {q.data?.length === 0 && <Text size="sm">No experiments yet. Start one to compare your first models.</Text>}
      {(q.data?.length ?? 0) > 0 && (
        <Table.ScrollContainer minWidth={820}>
          <Table {...density} striped highlightOnHover>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Experiment</Table.Th>
                <Table.Th>Stocks</Table.Th>
                <Table.Th>Trained</Table.Th>
                <Table.Th>Best model</Table.Th>
                <Table.Th ta="right">Sharpe</Table.Th>
                <Table.Th ta="right">IC</Table.Th>
                <Table.Th ta="right">IC t</Table.Th>
                <Table.Th ta="right">Accuracy</Table.Th>
                <Table.Th>Created</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {q.data!.map((e) => {
                const top = best(e)
                return (
                  <Table.Tr key={e.id}>
                    <Table.Td>
                      <Anchor component={Link} to={`/models/${e.id}`}>
                        {e.experiment.name}
                      </Anchor>
                    </Table.Td>
                    <Table.Td>{universeLabel(e.experiment.dataset)}</Table.Td>
                    <Table.Td>
                      {e.trials.filter((t) => t.status === 'succeeded').length}/{e.trials.length}
                    </Table.Td>
                    <Table.Td>{top ? `${top.network}, ${loss(top.loss)}` : '–'}</Table.Td>
                    {(['sharpe_ratio', 'ic', 'ic_t', 'accuracy'] as const).map((m) => (
                      <Table.Td key={m} ta="right" ff="monospace">
                        {metricText(m, top?.summary)}
                      </Table.Td>
                    ))}
                    <Table.Td>{new Date(e.created_at).toLocaleString()}</Table.Td>
                  </Table.Tr>
                )
              })}
            </Table.Tbody>
          </Table>
        </Table.ScrollContainer>
      )}
    </PageScaffold>
  )
}
