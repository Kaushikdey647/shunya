import { Button, Group, List, Modal, Text } from '@mantine/core'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { dataIncompleteFields } from '../api/dataIncomplete'
import { startDownload } from '../api/endpoints'
import ApiErrorAlert from './ApiErrorAlert'

const MAX_LISTED = 8

/**
 * Offers to download the missing bars when ``error`` is ``DATA_INCOMPLETE``; on confirm it queues
 * the download and navigates to ``/downloads``.
 */
export default function DataIncompletePrompt({ error }: { error: unknown }) {
  const fields = dataIncompleteFields(error)
  // The error object that was dismissed; a new error re-opens the prompt.
  const [dismissed, setDismissed] = useState<unknown>(null)
  const navigate = useNavigate()
  const qc = useQueryClient()

  const mut = useMutation({
    mutationFn: () =>
      startDownload({ tickers: fields!.tickers, start: fields!.start, end: fields!.end, dataset: fields!.dataset }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['downloads'] })
      void navigate('/downloads')
    },
  })

  if (!fields) return null
  const n = fields.tickers.length
  const shown = fields.tickers.slice(0, MAX_LISTED)

  return (
    <Modal
      opened={dismissed !== error}
      onClose={() => setDismissed(error)}
      title="Download missing data?"
      centered
    >
      <Text size="sm" mb="sm">
        Stored {fields.dataset === 'preclose' ? 'pre-close ' : ''}bars do not cover {fields.start} to {fields.end} for {n} ticker{n === 1 ? '' : 's'}.
        Download them from Alpaca now?
      </Text>
      <List size="sm" mb="md">
        {shown.map((t) => (
          <List.Item key={t}>
            {t}
            {fields.missing[t]?.length ? (
              <Text span c="dimmed" size="xs">
                {' '}
                ({fields.missing[t].map(([a, b]) => (a === b ? a : `${a} to ${b}`)).join(', ')})
              </Text>
            ) : null}
          </List.Item>
        ))}
        {n > MAX_LISTED ? <List.Item>and {n - MAX_LISTED} more</List.Item> : null}
      </List>
      <ApiErrorAlert error={mut.error} compact />
      <Group justify="flex-end" mt="md">
        <Button variant="default" onClick={() => setDismissed(error)}>
          Not now
        </Button>
        <Button loading={mut.isPending} onClick={() => mut.mutate()}>
          Download
        </Button>
      </Group>
    </Modal>
  )
}
