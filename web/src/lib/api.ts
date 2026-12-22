/** 后端 API 封装。 */

export interface Dims { technical: number; perceptual: number; composition: number; aesthetic: number }

export interface PhotoBrief {
  id: number
  rel_path: string
  name: string
  thumb_url: string
  /** 原图已被移动/删除时为真：只能显示缓存缩略图，详情大图会回退 */
  source_missing: boolean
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
  comment_en?: string
  issues?: string[]
  issues_en?: string[]
  post_process?: { tool: string; param: string; value: string; param_en?: string; value_en?: string }[]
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
  score_source: string | null
  local_dims: Partial<Dims>
  local_total: number | null
  llm_dims: Partial<Dims>
  llm_total: number | null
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
  use_subject_detection: boolean
  use_rembg: boolean
  use_pyiqa: boolean
  pyiqa_metric: string
  pyiqa_metrics: string[]
  score_mode: 'absolute' | 'percentile'
  model_weights: Record<string, number>
  iqa_status: { available: boolean; reason: string; metrics: string[] }
  rembg_status: { available: boolean; reason: string; model: string }
  use_llm: boolean
  llm_base_url: string
  llm_model: string
  llm_has_key: boolean
  llm_top_n: number
  llm_score_weight: number
  local_score_weight: number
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

/** 本地可选模型（下载后启用，打包版也能用） */
export interface LocalModelInfo {
  id: string
  name: string
  desc: string
  note: string
  size_mb: number
  metric: string
  weight_ready: boolean
  runtime_ready: boolean
  installed: boolean
  active: boolean
  weight_path: string | null
}

export interface LocalModelJob {
  running: boolean
  model_id: string
  stage: string
  pct: number
  detail: string
  error: string | null
  done: boolean
}

export interface LocalModelsResponse {
  models: LocalModelInfo[]
  runtime: {
    host_available: boolean
    external_available: boolean
    external_python: string | null
    backend: 'host' | 'external' | null
    runtime_dir: string
  }
  job: LocalModelJob
  /** 首个已启用的指标（兼容旧字段） */
  active_metric: string | null
  /** 全部已启用的指标（可同时启用多个，评分时取平均） */
  active_metrics: string[]
}

export interface PhotoListResponse { total: number; offset: number; limit: number; items: PhotoBrief[] }

export interface ExportItemBrief {
  photo_id: number
  src: string
  dst: string
  rel_path: string
  /** 导出后的目标相对路径：平铺时为文件名，保留层级时为相对路径 */
  dst_rel?: string
  total: number
  category: string | null
  kind: 'photo' | 'raw'
  /** 导出会写出的 sidecar 路径（RAW 为同名 .xmp，其余为 文件名.扩展名.xmp） */
  sidecar?: string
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
  raw_target_dir: string | null
  raw_missing: string[]
  raw_items: ExportItemBrief[]
}

export interface ExportResult {
  copied: number; moved: number; failed: number; sidecars: number; raw_copied: number
  /** 为 RAW 底片写出的 XMP sidecar 数量（照片的计入 sidecars） */
  raw_sidecars?: number
  errors: string[]; report_csv: string | null; report_json: string | null
}

export interface DeleteItemBrief {
  photo_id: number
  rel_path: string
  kind: 'photo' | 'raw'
  size: number
}

export interface DeletePlanResponse {
  count: number
  raw_count: number
  total_size_mb: number
  items: DeleteItemBrief[]
  raw_items: DeleteItemBrief[]
  raw_missing: string[]
  conflicts: string[]
}

export interface DeleteResult {
  deleted: number
  raw_deleted: number
  db_removed: number
  failed: string[]
  failed_count: number
}

export interface StatusResponse {
  job: JobState
  db: Record<string, number>
  source_root: string | null
  cost: { prompt_tokens: number; completion_tokens: number; total_tokens: number; requests: number; cached_hits: number; errors: number; estimated_cost: number; model?: string; price_in_per_m?: number; price_out_per_m?: number }
  model_status: AppConfig['model_status']
  classifier_status: AppConfig['classifier_status']
  /** 左侧「本地增强」状态：用户勾选的 pyiqa 画质模型（与内置模型层不同） */
  local_enhance: {
    enabled: boolean
    active_metrics: string[]
    ready_metrics: string[]
    pending_metrics: string[]
  }
  /** 评分基准：absolute=绝对分（跨批稳定），percentile=旧批内分位 */
  score_mode: 'absolute' | 'percentile'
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

  localModels: () => req<LocalModelsResponse>('/api/local-models'),

  installLocalModel: (modelId: string) =>
    req<{ ok: boolean; model_id: string }>('/api/local-models/install', {
      method: 'POST', body: JSON.stringify({ model_id: modelId }),
    }),

  localModelProgress: () => req<LocalModelJob>('/api/local-models/progress'),

  activateLocalModel: (modelId: string, enabled: boolean) =>
    req<{ ok: boolean; active_metric: string | null; active_metrics: string[] }>(
      '/api/local-models/activate', {
        method: 'POST', body: JSON.stringify({ model_id: modelId, enabled }),
      }),

  clearLocalModelError: () => req<{ ok: boolean }>('/api/local-models/clear-error', { method: 'POST' }),

  cancelLocalModel: () => req<{ ok: boolean }>('/api/local-models/cancel', { method: 'POST' }),

  scan: (payload: Record<string, unknown>) =>
    req<{ ok: boolean; source: string }>('/api/scan', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  rescore: (payload: Record<string, unknown>) =>
    req<{ ok: boolean; source: string }>('/api/rescore', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  stop: () => req<{ ok: boolean }>('/api/stop', { method: 'POST' }),

  resume: () => req<{ ok: boolean }>('/api/resume', { method: 'POST' }),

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

  setGroupBest: (groupId: string, photoId: number) =>
    req<{ ok: boolean; group_id: string; photo_id: number }>(
      `/api/group/${encodeURIComponent(groupId)}/best`, {
        method: 'POST', body: JSON.stringify({ photo_id: photoId }),
      }),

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

  reviewCount: (payload: Record<string, unknown>) =>
    req<{ count: number; mode: 'ids' | 'topn' }>('/api/review/count', {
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

  revealFile: (id: number) => req<{ ok: boolean }>(`/api/reveal/${id}`),

  deletePlan: (payload: Record<string, unknown>) =>
    req<DeletePlanResponse>('/api/delete/plan', {
      method: 'POST', body: JSON.stringify(payload),
    }),

  deleteRun: (payload: Record<string, unknown>) =>
    req<DeleteResult>('/api/delete/run', {
      method: 'POST', body: JSON.stringify(payload),
    }),
}
