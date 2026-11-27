/** 后端 API 封装。 */

export interface Dims { technical: number; perceptual: number; composition: number; aesthetic: number }

export interface PhotoBrief {
  id: number
  rel_path: string
  name: string
  thumb_url: string
  width: number | null
  height: number | null
  format: string | null
  file_size: number | null
  taken_at: string | null
  camera: string | null
  total: number | null
  dims: Partial<Dims>
  category: string | null
  reasons: string[]
  group_id: string | null
  is_group_best: number | null
  group_size: number
  decision: string | null
  note: string | null
  favorite: boolean
  scored_at: number | null
}

export interface Suggestion { tool: string; param: string; value: string; reason: string; priority: number }

export interface LlmReview {
  category?: string
  dimensions?: Partial<Dims>
  comment?: string
  issues?: string[]
  post_process?: { tool: string; param: string; value: string }[]
  keep?: boolean
}

export interface PhotoDetail {
  id: number
  path: string
  rel_path: string
  thumb_path: string | null
  width: number | null
  height: number | null
  format: string | null
  exif: Record<string, string | number | null>
  total: number | null
  dims: Partial<Dims>
  category: string | null
  reasons: string[]
  group_id: string | null
  is_group_best: number | null
  decision: string | null
  note: string | null
  favorite: boolean
  sub_scores: Record<string, number | null>
  suggestions: Suggestion[]
  llm_review: LlmReview | null
  llm_tokens: { prompt: number; completion: number }
}

export interface TemplateInfo { label: string; weights: Record<string, number>; focus: string[] }

export interface AppConfig {
  source_dir: string | null
  target_dir: string | null
  default_target_dir: string | null
  copy_mode: string
  use_models: boolean
  use_llm: boolean
  llm_base_url: string
  llm_model: string
  llm_has_key: boolean
  llm_top_n: number
  remember_key: boolean
  remember_config: boolean
  home: string
  presets: { label: string; base_url: string; model: string }[]
  categories: Record<string, string>
  dimensions: Record<string, string>
  templates: Record<string, TemplateInfo>
  model_status: { available: boolean; error: string | null; metrics: string[]; device: string; version: string }
  classifier_status: { clip_available: boolean; clip_error: string | null; fallback: string; version: string }
  prompt_version: string
}

export interface JobState {
  running: boolean
  stage: string
  done: number
  total: number
  detail: string
}

export interface PhotoListResponse { total: number; offset: number; limit: number; items: PhotoBrief[] }

export interface ExportItemBrief {
  photo_id: number
  src: string
  dst: string
  rel_path: string
  total: number
  category: string | null
  kind: 'photo' | 'raw'
}

export interface ExportPlanResponse {
  count: number
  target_dir: string | null
  mode: string
  conflicts: string[]
  total_size: number
  total_size_mb: number
  items: ExportItemBrief[]
  raw_count: number
  raw_missing: string[]
  raw_items: ExportItemBrief[]
}

export interface ExportResult {
  copied: number; moved: number; failed: number; sidecars: number; raw_copied: number
  errors: string[]; report_csv: string | null; report_json: string | null
}

export interface StatusResponse {
  job: JobState
  db: Record<string, number>
  source_root: string | null
  cost: { prompt_tokens: number; completion_tokens: number; total_tokens: number; requests: number; cached_hits: number; errors: number; estimated_cost: number }
  model_status: AppConfig['model_status']
  classifier_status: AppConfig['classifier_status']
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
  })
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const body = await res.json()
      detail = body.detail || detail
    } catch { /* 忽略非 JSON 错误体 */ }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getConfig: () => req<AppConfig>('/api/config'),

  setConfig: (payload: Record<string, unknown>) =>
    req<{ ok: boolean; llm_has_key: boolean }>('/api/config', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  getStatus: () => req<StatusResponse>('/api/status'),

  getProgress: () => req<JobState>('/api/progress'),

  scan: (payload: Record<string, unknown>) =>
    req<{ ok: boolean; source: string }>('/api/scan', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  stop: () => req<{ ok: boolean }>('/api/stop', { method: 'POST' }),

  listPhotos: (params: Record<string, string | number | boolean | undefined>) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') qs.set(k, String(v))
    })
    return req<PhotoListResponse>(`/api/photos?${qs.toString()}`)
  },

  getPhoto: (id: number) => req<PhotoDetail>(`/api/photos/${id}`),

  getGroup: (groupId: string) =>
    req<{ group_id: string; count: number; members: PhotoBrief[] }>(`/api/group/${encodeURIComponent(groupId)}`),

  categoryCounts: (scope?: string) =>
    req<Record<string, number>>(`/api/category-counts${scope ? `?scope=${scope}` : ''}`),

  historyStats: () => req<{ scored: number; favorite: number }>('/api/history/stats'),

  toggleFavorite: (id: number) =>
    req<{ ok: boolean; favorite: boolean }>(`/api/favorite/${id}`, { method: 'POST' }),

  setOverride: (payload: Record<string, unknown>) =>
    req<{ ok: boolean }>('/api/override', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  llmHealth: () => req<{ ok: boolean; error?: string; models?: string[] }>('/api/llm/health'),

  review: (payload: Record<string, unknown>) =>
    req<{ ok: boolean }>('/api/review', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  exportPlan: (payload: Record<string, unknown>) =>
    req<ExportPlanResponse>('/api/export/plan', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  exportRun: (payload: Record<string, unknown>) =>
    req<ExportResult>('/api/export/run', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  pickFolder: () => req<{ path: string | null }>('/api/pick-folder'),
}
