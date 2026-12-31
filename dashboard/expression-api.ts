import type { BatchReviewItem } from '@/types/expression'

type ReviewRow = { session_id: string; created_at: number }
type LogRow = { session_id: string; created_at: string }

const bridge = window.AstrBotPluginView
const resource = 'learning/expressions'

export async function getExpressionChatTargets() {
  const result = await bridge.apiGet(resource, { limit: 1 })
  return Object.entries(result.session_names).map(([chat_id, chat_name]) => ({ chat_id, chat_name }))
}

export { getExpressionChatTargets as getChatList }

export async function getReviewStats() {
  const result = await bridge.apiGet(`${resource}/review/stats`)
  return result
}

export async function getReviewList({ page, page_size, filter_type, search, order, exclude_ids }) {
  const result = await bridge.apiGet(`${resource}/review/list`, {
    page, page_size, filter_type, search: search ?? '', order: order ?? 'latest',
    exclude_ids: exclude_ids?.join(',') ?? '',
  })
  return { data: result.items.map((row: ReviewRow) => ({ ...row, chat_name: result.session_names[row.session_id],
    chat_id: row.session_id, create_date: row.created_at })), total: result.total }
}

export async function batchReviewExpressions(items: BatchReviewItem[]) {
  return bridge.apiPost(`${resource}/review/batch`, { items })
}

export async function getExpressionReviewLogs({ limit, passed, chat_id }) {
  const result = await bridge.apiGet(`${resource}/reviews`, {
    limit, session_id: chat_id ?? '', ...(passed === undefined ? {} : { passed: String(passed) }),
  })
  return { data: result.items.map((row: LogRow) => ({ ...row,
    chat_name: result.session_names[row.session_id], created_at: Date.parse(row.created_at) / 1000 })) }
}

export async function approveExpressionReviewLog(id: string) {
  return bridge.apiPost(`${resource}/reviews/${encodeURIComponent(id)}/approve`, {})
}
