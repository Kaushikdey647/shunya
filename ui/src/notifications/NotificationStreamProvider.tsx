import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { notifications } from '@mantine/notifications'
import { setClientNotificationSink } from './clientSink'
import { NotificationStreamContext } from './notificationStreamContext'
import type { ClientNotificationInput, NotificationLevel, StoredNotification } from './types'

const MAX_ITEMS = 200
const TOAST_MS = 10_000

function levelColor(level: NotificationLevel): string {
  switch (level) {
    case 'error':
      return 'red'
    case 'warning':
      return 'yellow'
    case 'info':
      return 'blue'
    default: {
      const _exhaustive: never = level
      return _exhaustive
    }
  }
}

function showAppToast(item: StoredNotification): void {
  const title =
    item.title ??
    item.code ??
    (item.source === 'http' ? 'Request failed' : item.level === 'error' ? 'Error' : 'Notice')

  notifications.show({
    id: item.id,
    title,
    message: item.message,
    color: levelColor(item.level),
    autoClose: TOAST_MS,
    allowClose: true,
  })
}

/**
 * Local notification history + Mantine toasts (HTTP client sink only).
 * Server push fan-out was removed (#16).
 */
export function NotificationStreamProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<StoredNotification[]>([])

  const append = useCallback((item: StoredNotification) => {
    setItems((prev) => [item, ...prev].slice(0, MAX_ITEMS))
    showAppToast(item)
  }, [])

  const onClientSink = useCallback(
    (n: ClientNotificationInput) => {
      append({
        id: crypto.randomUUID(),
        ts: new Date().toISOString(),
        level: n.level,
        message: n.message,
        code: n.code,
        title: n.title,
        context: n.context,
        source: n.source ?? 'http',
      })
    },
    [append],
  )

  useEffect(() => {
    setClientNotificationSink(onClientSink)
    return () => setClientNotificationSink(null)
  }, [onClientSink])

  const value = useMemo(() => ({ items }), [items])

  return <NotificationStreamContext.Provider value={value}>{children}</NotificationStreamContext.Provider>
}
