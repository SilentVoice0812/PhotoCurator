import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { MouseEvent as ReactMouseEvent, ReactNode } from 'react'
import {
  api, AppConfig, DeletePlanResponse, ExportPlanResponse, JobState, LocalModelsResponse,
  PhotoBrief, PhotoDetail, StatusResponse,
} from './lib/api'
import './styles.css'
import { useI18n } from './i18n'

/* -------------------------------------------------------------------------- */
/* 内联 SVG 图标：统一 1.7px 线性描边，颜色继承 currentColor，自动适配明暗主题。 */
/* -------------------------------------------------------------------------- */
type IconName = 'spec' | 'moon' | 'sun' | 'heart' | 'heartFill' | 'search' | 'caret'
  | 'sortDown' | 'sortUp' | 'sparkle' | 'check' | 'close' | 'stack' | 'warning'
  | 'chevronLeft' | 'chevronRight' | 'zoomIn' | 'zoomOut' | 'reset' | 'info'
  | 'folder' | 'filter'

const ICON_PATHS: Record<IconName, ReactNode> = {
  spec: <><path d="M6 3h9l4 4v14H6z" /><path d="M14 3v5h5" /><path d="M9 13h7M9 17h7" /></>,
  moon: <path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a6.8 6.8 0 0 0 10.5 10.5z" />,
  sun: <><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></>,
  heart: <path d="M12 20s-7.5-4.7-9.3-9.2C1.3 7.2 3.4 4 6.8 4c2 0 3.6 1.2 5.2 3 1.6-1.8 3.2-3 5.2-3 3.4 0 5.5 3.2 4.1 6.8C19.5 15.3 12 20 12 20z" />,
  heartFill: <path d="M12 20s-7.5-4.7-9.3-9.2C1.3 7.2 3.4 4 6.8 4c2 0 3.6 1.2 5.2 3 1.6-1.8 3.2-3 5.2-3 3.4 0 5.5 3.2 4.1 6.8C19.5 15.3 12 20 12 20z" fill="currentColor" stroke="none" />,
  search: <><circle cx="10.5" cy="10.5" r="6.5" /><path d="M15.5 15.5L21 21" /></>,
  caret: <path d="M6 9l6 6 6-6" />,
  sortDown: <path d="M12 4v16m0 0l-5-5m5 5l5-5" />,
  sortUp: <path d="M12 20V4m0 0L7 9m5-5l5 5" />,
  sparkle: <><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" /><path d="M19 16l.7 2L22 19l-2.3.9L19 22l-.7-2.1L16 19l2.3-1z" /></>,
  check: <path d="M4 12.5l5 5L20 6.5" />,
  close: <path d="M5 5l14 14M19 5L5 19" />,
  stack: <><rect x="7" y="3" width="13" height="13" rx="1.5" /><path d="M4 7v13h13" /></>,
  warning: <><path d="M12 3l9.5 17H2.5z" /><path d="M12 9v5M12 17.2v.1" /></>,
  chevronLeft: <path d="M15 4l-8 8 8 8" />,
  chevronRight: <path d="M9 4l8 8-8 8" />,
  zoomIn: <><circle cx="10.5" cy="10.5" r="6.5" /><path d="M10.5 7.5v6M7.5 10.5h6M15.5 15.5L21 21" /></>,
  zoomOut: <><circle cx="10.5" cy="10.5" r="6.5" /><path d="M7.5 10.5h6M15.5 15.5L21 21" /></>,
  reset: <><path d="M4 11a8 8 0 1 1 2.3 6.7" /><path d="M4 5v6h6" /></>,
  info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v6M12 7.5v.1" /></>,
  folder: <path d="M3 6.5h6l2 2h10v10a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5z" />,
  filter: <path d="M3 5h18l-7 8v6l-4 2v-8z" />,
}

function Icon({ name, size = 16, className = '' }: { name: IconName; size?: number; className?: string }) {
  return (
    <svg className={`ic ${className}`} width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round"
      aria-hidden="true" focusable="false">
      {ICON_PATHS[name]}
    </svg>
  )
}

const STEPS = [
  { no: '01', key: 'setup', target: 'setup', title: "源与目标", desc: "选择路径与输出方式", danger: false },
  { no: '02', key: 'scan', target: 'score', title: "扫描分类", desc: "递归扫描与题材识别", danger: false },
  { no: '03', key: 'score', target: 'score', title: "本地评分", desc: "四维打分与连拍去重", danger: false },
  { no: '04', key: 'export', target: 'export', title: "筛选导出", desc: "阈值筛选与安全落盘", danger: false },
  { no: '05', key: 'delete', target: 'delete', title: "物理删除", desc: "不可逆 · 不进回收站", danger: true },
] as const

type StepKey = typeof STEPS[number]['key']

const DIM_KEYS = ['technical', 'perceptual', 'composition', 'aesthetic'] as const

const STAGE_LABELS: Record<string, string> = {
  scan: "扫描文件", analyze: "本地评分", fuse: "融合去重",
  llm: "大模型点评", export: "导出", done: "完成", error: "出错",
}

/** 源目录未显式指定目标时，默认输出到源目录下的 like/。 */
function likeDirOf(source?: string | null): string {
  if (!source) return ''
  return `${source.replace(/[\\/]+$/, '')}\\like`
}

/** 分数 → 星级：0-20→1★，21-40→2★，41-60→3★，61-80→4★，81-100→5★。 */
function scoreToStar(score: number | null | undefined): number {
  if (score == null || !Number.isFinite(score)) return 0
  return Math.min(5, Math.max(1, Math.ceil(score / 20)))
}

/** 星级 → 区间代表分数（中点）：1★=10，2★=30，3★=50，4★=70，5★=90。 */
function starToScore(star: number): number {
  return (Math.min(5, Math.max(1, star)) - 1) * 20 + 10
}

/** 星级区间对应筛选条件：选 N★ 等价于分数落在 ((N-1)*20, N*20]。 */
function starRange(star: number): { min_score?: number; max_score?: number } {
  if (star <= 0) return {}
  return { min_score: star === 1 ? 0 : (star - 1) * 20 + 1, max_score: star * 20 }
}

/** 星级文本：实心★ + 空心☆。 */
function starText(star: number): string {
  return '★'.repeat(star) + '☆'.repeat(Math.max(0, 5 - star))
}

/** 分数环：SVG 圆环按总分填充，颜色随分数档位变化。 */
function ScoreRing({ score, size = 88 }: { score: number | null; size?: number }) {
  const { t } = useI18n()
  const val = score == null || !Number.isFinite(score) ? null : Math.max(0, Math.min(100, score))
  const r = 42
  const circumference = 2 * Math.PI * r
  const offset = circumference * (1 - (val ?? 0) / 100)
  return (
    <svg className={`score-ring tier-${val == null ? 'na' : scoreToStar(val)}`}
      width={size} height={size} viewBox="0 0 100 100" role="img"
      aria-label={val == null ? t('尚未评分') : t('总分 {0}', Math.round(val))}>
      <circle className="ring-track" cx="50" cy="50" r={r} />
      {val != null && (
        <circle className="ring-value" cx="50" cy="50" r={r}
          strokeDasharray={circumference} strokeDashoffset={offset}
          transform="rotate(-90 50 50)" />
      )}
      <text className="ring-num" x="50" y="55" textAnchor="middle">
        {val == null ? '—' : Math.round(val)}
      </text>
    </svg>
  )
}

/** 维度分数 → 语义色 class：<50 弱项 / <75 中等 / ≥75 强项。 */
function dimTier(v: number): string {
  if (v < 0.5) return 'weak'
  if (v < 0.75) return 'mid'
  return 'strong'
}

/** 可筛选的图片格式（与扫描器支持的扩展名一致）。 */
const FORMAT_OPTIONS = [
  { value: 'jpg', label: 'JPG' },
  { value: 'jpeg', label: 'JPEG' },
  { value: 'png', label: 'PNG' },
  { value: 'heic', label: 'HEIC' },
  { value: 'webp', label: 'WebP' },
  { value: 'tif', label: 'TIFF' },
  { value: 'bmp', label: 'BMP' },
  { value: 'raw', label: "全部 RAW" },
  { value: 'nef', label: "NEF · 尼康" },
  { value: 'nrw', label: "NRW · 尼康" },
  { value: 'cr3', label: "CR3 · 佳能" },
  { value: 'cr2', label: "CR2 · 佳能" },
  { value: 'crw', label: "CRW · 佳能" },
  { value: 'arw', label: "ARW · 索尼" },
  { value: 'sr2', label: "SR2 · 索尼" },
  { value: 'raf', label: "RAF · 富士" },
  { value: 'orf', label: "ORF · 奥林巴斯" },
  { value: 'rw2', label: "RW2 · 松下" },
  { value: 'rwl', label: "RWL · 徕卡" },
  { value: 'pef', label: "PEF · 宾得" },
  { value: 'ptx', label: "PTX · 宾得" },
  { value: 'dng', label: "DNG · 通用" },
  { value: 'x3f', label: "X3F · 适马" },
  { value: 'srw', label: "SRW · 三星" },
  { value: '3fr', label: "3FR · 哈苏" },
  { value: 'iiq', label: "IIQ · 飞思" },
]

export default function App() {
  const { t, tl, lang, toggleLang } = useI18n()
  // 大模型点评文案按界面语言选择：英文模式优先英文字段，缺失/为空时回退中文。
  // 这样旧缓存（纯中文 payload）和模型偶尔漏给英文字段的情况都能正常显示。
  const pickText = (zh?: string, en?: string): string =>
    lang === 'en' && en && en.trim() ? en : (zh ?? '')
  const [theme, setTheme] = useState<'light' | 'dark'>('light')
  const [step, setStep] = useState<StepKey>('setup')
  const [cfg, setCfg] = useState<AppConfig | null>(null)
  const [status, setStatus] = useState<StatusResponse | null>(null)
  const [photos, setPhotos] = useState<PhotoBrief[]>([])
  const [photoTotal, setPhotoTotal] = useState(0)
  const [catCounts, setCatCounts] = useState<Record<string, number>>({})
  const [detail, setDetail] = useState<PhotoDetail | null>(null)
  // 原图预览失败时回退到缓存缩略图，并给出明确提示（不再是黑块/碎图）
  const [previewFallback, setPreviewFallback] = useState(false)
  const inspectorRef = useRef<HTMLElement | null>(null)
  // 视图：默认「历史评分」（全库已评分），扫描后切到 source，可切到收藏
  const [view, setView] = useState<'source' | 'history' | 'favorite'>('history')
  const [histStats, setHistStats] = useState<{ scored: number; favorite: number }>({ scored: 0, favorite: 0 })
  const [page, setPage] = useState(0)
  // 分页游标镜像：供「保留已加载页」的刷新使用。不把 page 放进 refreshPhotos
  // 依赖里，否则加载更多后 refreshPhotos 变化会触发重新拉取第一页。
  const pageRef = useRef(0)
  const PAGE_SIZE = 60
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [activeId, setActiveId] = useState<number | null>(null)
  // 区间选择的锚点：记录上一次「普通点击」的照片 id，
  // 之后 Shift+点击 / Ctrl+Shift+点击 都以它为起点选到目标照片。
  const anchorIdRef = useRef<number | null>(null)
  // 导出范围：filter=按列表当前筛选条件直接导出；selected=按用户逐张勾选导出
  const [exportMode, setExportMode] = useState<'filter' | 'selected'>('filter')
  const [excluded, setExcluded] = useState<Set<number>>(new Set())
  const [filterCat, setFilterCat] = useState<string>('')
  const [minScore, setMinScore] = useState(0)
  // 星级筛选：0=全部，1~5 对应分数区间 0-20 / 21-40 / 41-60 / 61-80 / 81-100
  const [filterStar, setFilterStar] = useState(0)
  // 排序：字段 + 方向（asc/desc）
  const [sortBy, setSortBy] = useState<'total' | 'name' | 'size' | 'taken'>('total')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  // 拍摄日期区间（YYYY-MM-DD）与图片格式筛选
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [formatFilter, setFormatFilter] = useState<string>('')
  // 文件名模糊搜索：与列表/导出/删除共用同一筛选条件
  const [search, setSearch] = useState('')
  // 评分状态筛选：''=全部 / unscored=未评分 / local=已本地评分 / ai=已AI评分
  // 与列表、批量点评、导出、删除共用同一条件，保证「所见即所得」
  const [scoreStatus, setScoreStatus] = useState<string>('')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [showFormatMenu, setShowFormatMenu] = useState(false)
  // 一键 AI 点评下拉：按筛选结果 / 按勾选照片
  const [showReviewMenu, setShowReviewMenu] = useState(false)
  // 导出附带文件（用户勾选）：XMP sidecar 与 report.csv/json
  const [writeSidecar, setWriteSidecar] = useState(true)
  const [writeReports, setWriteReports] = useState(true)
  // RAW 底片目录：按文件名匹配导出；底片目标目录与照片分开
  const [rawSourceDir, setRawSourceDir] = useState('')
  const [rawTargetDir, setRawTargetDir] = useState('')
  // 导出时是否保留源目录层级（如 P0/DSC_1111.JPG）；默认平铺，照片直接落在目标目录
  const [preserveStructure, setPreserveStructure] = useState(false)
  // 相似组堆叠展开时的成员数据（group_id -> 成员列表）
  const [stackMembers, setStackMembers] = useState<Record<string, PhotoBrief[]>>({})
  const [expandedStack, setExpandedStack] = useState<string | null>(null)
  const [job, setJob] = useState<JobState>({ running: false, stage: '', done: 0, total: 0, detail: '' })
  const [toast, setToast] = useState<{ text: string; kind?: 'ok' | 'error' } | null>(null)
  const [showExport, setShowExport] = useState(false)
  const [showLlm, setShowLlm] = useState(false)
  const [showScoring, setShowScoring] = useState(false)
  // 本地可选模型：下载进度轮询
  const [localModels, setLocalModels] = useState<LocalModelsResponse | null>(null)
  const [rememberKey, setRememberKey] = useState(false)
  // 单张 AI 点评的独立进度（与全局 job 分开：单张点评 total=1，进度条没意义，
  // 这里用「阶段文案 + 耗时计时」来表达"正在做什么"）
  const [reviewing, setReviewing] = useState<{ photoId: number; startedAt: number } | null>(null)
  // 缩略图上的逐张进度动画：后端每处理完一张就上报一次，进度环在**整个处理期间**
  // 都留在那张卡片上（0→95% 平滑推进），直到下一张上报或任务结束才收起。
  type ThumbProgress = { pct: number; kind: 'score' | 'review' }
  const [thumbProgress, setThumbProgress] = useState<Record<number, ThumbProgress>>({})
  const thumbTick = useRef<Record<number, number>>({})
  const thumbFade = useRef<Record<number, number>>({})
  const lastThumbKey = useRef('')
  // 当前正在播放进度动画的卡片：后端「开始处理」与「处理完成」都会上报同一个
  // photo_id，这里去重，避免完成后把同一张的百分比重新从 0 开始。
  const activeThumbIdRef = useRef<number | null>(null)
  // 当前缩略列表的显示顺序，提交点评时带给后端，保证从第一张开始顺序处理
  const displayOrderRef = useRef<number[]>([])
  // 评分动画收起后，真实总分要等融合阶段才落库；这段时间先把卡片标记为已评分，
  // 否则用户会看到「评分完成 → 又变回待评分」的回退。
  const [locallyDone, setLocallyDone] = useState<Set<number>>(new Set())
  // 批量 AI 点评：按筛选条件或多选，先预览张数再提交
  // 导出成功后隐藏上一轮扫描完成摘要，避免和「导出成功」提示并存
  const [hideDoneStrip, setHideDoneStrip] = useState(false)
  const [showBatchReview, setShowBatchReview] = useState(false)
  const [batchReviewCount, setBatchReviewCount] = useState(0)
  const [batchReviewMode, setBatchReviewMode] = useState<'ids' | 'topn'>('ids')
  const [batchReviewPending, setBatchReviewPending] = useState<'filter' | 'selected'>('filter')
  const [elapsed, setElapsed] = useState(0)
  const [showSpec, setShowSpec] = useState(false)
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; photo: PhotoBrief } | null>(null)
  const [showInfo, setShowInfo] = useState(false)
  const [lightboxId, setLightboxId] = useState<number | null>(null)
  const [lightboxZoom, setLightboxZoom] = useState(1)
  const [lightboxPan, setLightboxPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 })
  const dragRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null)
  const [plan, setPlan] = useState<ExportPlanResponse | null>(null)
  // 物理删除：范围沿用 exportMode，底片可选并单独给目录
  const [deleteRaw, setDeleteRaw] = useState(false)
  const [deleteRawDir, setDeleteRawDir] = useState('')
  const [showDelete, setShowDelete] = useState(false)
  const [deletePlan, setDeletePlan] = useState<DeletePlanResponse | null>(null)
  const [scoreOverride, setScoreOverride] = useState('')
  const [busy, setBusy] = useState(false)
  const toastTimer = useRef<number | null>(null)
  // 记录当前提示的存活截止时间：任务完成提示不能覆盖用户主动操作的结果提示
  // （例如导出成功后，迟到的「扫描与评分完成」不该把「导出成功」顶掉）
  const toastRef = useRef<{ text: string; kind?: 'ok' | 'error'; until: number } | null>(null)
  const wasRunning = useRef(false)
  // RAW 底片目录默认跟随当前扫描路径；用户一旦手动改过就以手动值为准
  const rawSourceTouched = useRef(false)
  const deleteRawDirTouched = useRef(false)
  // 目标目录：优先用户显式设置 → 源目录下的 like/ → 空（未选源目录时）
  const effectiveTarget = cfg?.target_dir || likeDirOf(cfg?.source_dir) || cfg?.default_target_dir || ''
  /** 导出范围说明：跟随当前视图，避免用户误以为导的是当前源目录。 */
  const scopeLabel = view === 'favorite' ? t("收藏") : view === 'history' ? t("历史评分") : t("本次扫描结果")
  /** 当前生效的分数筛选：选了星级就以星级区间为准，否则用最低分滑块。 */
  const scoreFilter = useMemo(
    () => filterStar > 0
      ? starRange(filterStar)
      : { min_score: minScore > 0 ? minScore : undefined, max_score: undefined },
    [filterStar, minScore],
  )
  /** 评分状态筛选项的中文标签（筛选摘要与下拉框共用）。 */
  const SCORE_STATUS_LABEL: Record<string, string> = {
    unscored: t("未评分"), local: t("已本地评分"), ai: t("已AI评分"),
  }
  /** 当前生效的列表筛选条件摘要，用于「按筛选条件导出」的所见即所得说明。 */
  const filterDesc = [
    filterCat ? t("分类「{0}」", tl(cfg?.categories[filterCat] || filterCat)) : '',
    scoreStatus ? t("评分状态「{0}」", SCORE_STATUS_LABEL[scoreStatus] || scoreStatus) : '',
    filterStar > 0 ? t("{0} 星", filterStar) : minScore > 0 ? t("最低 {0} 分", minScore) : '',
    dateFrom ? t("{0} 起", dateFrom) : '',
    dateTo ? t("{0} 止", dateTo) : '',
    formatFilter ? t("格式 {0}", formatFilter) : '',
    search.trim() ? t("文件名含「{0}」", search.trim()) : '',
  ].filter(Boolean).join(' · ')

  const notify = useCallback((text: string, kind: 'ok' | 'error' = 'ok') => {
    const until = Date.now() + 4200
    setToast({ text, kind })
    toastRef.current = { text, kind, until }
    if (toastTimer.current) window.clearTimeout(toastTimer.current)
    toastTimer.current = window.setTimeout(() => {
      setToast(null)
      toastRef.current = null
    }, 4200)
  }, [])

  // 主题
  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  // 左侧步骤高亮跟随主内容区滚动；点击导航触发的平滑滚动由浏览器处理，
  // 这里用 root=stage 的 IntersectionObserver 反推当前所在 section。
  const navClickUntil = useRef(0)
  useEffect(() => {
    const stage = document.querySelector('.stage')
    if (!stage) return
    const targets = STEPS.map((s) => document.getElementById(s.target)).filter(
      (el, i, arr): el is HTMLElement => !!el && arr.indexOf(el) === i
    )
    if (!targets.length) return
    const visible = new Map<string, number>()
    const observer = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (e.isIntersecting) visible.set(e.target.id, e.intersectionRatio)
        else visible.delete(e.target.id)
      }
      // 取可见比例最高的 section；没有可见 section 时保持原样（避免跳变）
      let bestId: string | null = null
      let best = 0
      visible.forEach((ratio, id) => { if (ratio > best) { best = ratio; bestId = id } })
      if (bestId && Date.now() >= navClickUntil.current) {
        const matched = STEPS.find((s) => s.target === bestId)
        if (matched) setStep(matched.key)
      }
    }, { root: stage, threshold: [0, 0.15, 0.35, 0.6] })
    targets.forEach((t) => observer.observe(t))
    return () => observer.disconnect()
  }, [])

  // 初始加载配置
  useEffect(() => {
    api.getConfig().then((c) => {
      setCfg(c)
      setRememberKey(!!c.remember_key)
    }).catch((e) => notify(String(e), 'error'))
  }, [notify])

  // RAW 底片目录默认 = 当前扫描路径（cfg.source_dir）。用户改过扫描路径且未手动
  // 指定底片目录时自动跟随；一旦手动编辑过底片目录（含清空）就不再覆盖。
  const scanRoot = cfg?.source_dir || ''
  useEffect(() => {
    if (!scanRoot) return
    if (!rawSourceTouched.current) setRawSourceDir(scanRoot)
    if (!deleteRawDirTouched.current) setDeleteRawDir(scanRoot)
  }, [scanRoot])

  // 进度轮询：任务运行时高频（800ms），空闲时降频（4s）。
  // 旧实现是固定 900ms 的 setInterval —— 空闲时也一直在打接口，
  // 而且慢请求会叠加（上一笔没回来下一笔又发出去了）。
  // 改成 setTimeout 链 + 在途保护：上一笔没返回就不再发新的。
  useEffect(() => {
    let alive = true
    let timer: number | undefined
    let inflight = false
    const tick = async () => {
      if (inflight) return
      inflight = true
      let running = false
      try {
        const j = await api.getProgress()
        if (alive) {
          setJob(j)
          running = j.running
        }
      } catch {
        /* 瞬时失败忽略，下一轮再试 */
      } finally {
        inflight = false
      }
      if (alive) timer = window.setTimeout(tick, running ? 800 : 4000)
    }
    tick()
    return () => {
      alive = false
      if (timer) window.clearTimeout(timer)
    }
  }, [])

  // 拉取照片列表：历史/收藏视图跨目录分页，source 视图只看当前源目录。
  // 始终从第 0 页重新加载；「加载更多」单独走 loadMore 追加，避免重复渲染整页。
  const listParams = useCallback((offset: number, limit: number = PAGE_SIZE) => ({
    limit, offset, scope: view === 'source' ? 'source' : view,
    sort: sortBy, order: sortDir,
    category: filterCat || undefined,
    min_score: scoreFilter.min_score,
    max_score: scoreFilter.max_score,
    date_from: dateFrom || undefined,
    date_to: dateTo || undefined,
    formats: formatFilter || undefined,
    search: search.trim() || undefined,
    score_status: scoreStatus || undefined,
  }), [view, sortBy, sortDir, filterCat, scoreFilter, dateFrom, dateTo, formatFilter, search, scoreStatus])

  const refreshPhotos = useCallback(async () => {
    try {
      setPage(0)
      pageRef.current = 0
      const r = await api.listPhotos(listParams(0))
      setPhotos(r.items)
      setPhotoTotal(r.total)
      api.categoryCounts(view === 'source' ? 'source' : view).then(setCatCounts).catch(() => {})
      api.historyStats().then(setHistStats).catch(() => {})
    } catch (e) {
      notify(String(e), 'error')
    }
  }, [listParams, view, notify])

  // 加载更多：追加下一页，不重新渲染整页历史
  const loadMore = useCallback(async () => {
    try {
      const nextPage = page + 1
      const r = await api.listPhotos(listParams(nextPage * PAGE_SIZE))
      setPhotos((prev) => [...prev, ...r.items])
      setPage(nextPage)
      pageRef.current = nextPage
    } catch (e) {
      notify(String(e), 'error')
    }
  }, [listParams, page, notify])

  // 扫描/评分进行中的列表刷新：保留用户已点开的「加载更多」页，
  // 只更新这些照片的分数与状态，不再重置回第一页把展开内容冲掉。
  const refreshPhotosKeepLoaded = useCallback(async () => {
    try {
      const limit = (pageRef.current + 1) * PAGE_SIZE
      const r = await api.listPhotos(listParams(0, limit))
      setPhotos(r.items)
      setPhotoTotal(r.total)
      api.categoryCounts(view === 'source' ? 'source' : view).then(setCatCounts).catch(() => {})
      api.historyStats().then(setHistStats).catch(() => {})
    } catch (e) {
      notify(String(e), 'error')
    }
  }, [listParams, view, notify])

  // 评分中每个进度 tick 都会触发一次列表刷新；已加载多页时每 tick 全量重拉
  // 既浪费带宽也会让缩略图闪动。这里限制成最快 2s 一次，且同一时刻只发一笔请求。
  const listRefreshAt = useRef(0)
  const listRefreshing = useRef(false)
  const refreshPhotosThrottled = useCallback(async () => {
    const now = Date.now()
    if (listRefreshing.current || now - listRefreshAt.current < 2000) return
    listRefreshAt.current = now
    listRefreshing.current = true
    try {
      await refreshPhotosKeepLoaded()
    } finally {
      listRefreshing.current = false
    }
  }, [refreshPhotosKeepLoaded])

  useEffect(() => { refreshPhotos() }, [refreshPhotos])

  // 启动时加载运行状态（此前只在任务完成后刷新，刚打开时一直显示空值）
  useEffect(() => { api.getStatus().then(setStatus).catch(() => {}) }, [])

  // 设置弹窗打开时拉取本地模型状态；安装进行中持续轮询进度
  useEffect(() => {
    if (!showLlm && !showScoring) return
    api.localModels().then(setLocalModels).catch(() => {})
  }, [showLlm, showScoring])
  useEffect(() => {
    if (!showLlm || !localModels?.job.running) return
    const timer = window.setInterval(() => {
      api.localModels().then((r) => {
        setLocalModels(r)
        if (!r.job.running && r.job.done) {
          api.getConfig().then(setCfg).catch(() => {})
          api.getStatus().then(setStatus).catch(() => {})
          notify(t("本地模型已下载并自动启用：{0}", r.models.find((m) => m.active)?.name || '未知模型'))
        }
      }).catch(() => {})
    }, 800)
    return () => window.clearInterval(timer)
  }, [showLlm, localModels?.job.running])

  // 任务进行中刷新照片列表；完成后刷新状态并提示结果
  useEffect(() => {
    if (job.running && (job.stage === 'scan' || job.stage === 'analyze')) {
      refreshPhotosThrottled()
    }
    if (wasRunning.current && !job.running) {
      refreshPhotos()
      api.getStatus().then(setStatus).catch(() => {})
      if (job.stage === 'error') notify(t("处理失败：{0}", job.detail), 'error')
      else if (job.stage === 'done') {
        // 用户刚操作完（如导出成功）时，迟到的任务完成提示不覆盖已有结果
        const showing = toastRef.current
        if (!showing || showing.until <= Date.now()) notify(t("扫描与评分完成"))
      }
    }
    wasRunning.current = job.running
  }, [job.running, job.stage, job.done, job.detail, refreshPhotos, refreshPhotosThrottled, notify])

  /** 统一落详情：同步分数到列表，避免同名照片切来切去时卡片与面板各显示一个分数。 */
  const applyDetail = useCallback((d: PhotoDetail) => {
    setDetail(d)
    setScoreOverride(d.total != null ? String(Math.round(d.total)) : '')
    setPreviewFallback(false)
    setPhotos((prev) => prev.map((p) => p.id === d.id ? {
      ...p, total: d.total, dims: d.dims, category: d.category,
      favorite: d.favorite, decision: d.decision,
    } : p))
  }, [])

  // 详情面板跟随「最后勾选的一张」；取消勾选后回退到上一个勾选的
  useEffect(() => {
    setPreviewFallback(false)
    if (inspectorRef.current) inspectorRef.current.scrollTop = 0
    if (activeId == null) { setDetail(null); return }
    let alive = true
    api.getPhoto(activeId).then((d) => {
      if (alive) applyDetail(d)
    }).catch(() => { if (alive) setDetail(null) })
    return () => { alive = false }
  }, [activeId, applyDetail])

  // 点评计时：让「已等待 N 秒」实时跳动，用户能看到程序还活着
  useEffect(() => {
    if (!reviewing) { setElapsed(0); return }
    const t = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - reviewing.startedAt) / 1000))
    }, 500)
    return () => window.clearInterval(t)
  }, [reviewing])

  // 手动覆写 / 单张点评后刷新
  const reloadDetail = useCallback(async () => {
    if (activeId == null) return
    const d = await api.getPhoto(activeId)
    applyDetail(d)
    refreshPhotos()
  }, [activeId, applyDetail, refreshPhotos])

  const toggleSelect = (id: number) => {
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      // Set 保持插入顺序：最后添加的在末尾；删除后回退到倒数第二张
      const ids = Array.from(next)
      setActiveId(ids.length ? ids[ids.length - 1] : null)
      return next
    })
  }

  const clearSelection = () => {
    setSelected(new Set())
    setActiveId(null)
    setDetail(null)
    anchorIdRef.current = null
  }

  /** 当前是否有筛选条件生效（用于空状态提示：区分"没扫描"与"筛选后为空"）。 */
  const hasActiveFilter = !!(filterCat || scoreStatus || filterStar > 0 || minScore > 0 || dateFrom || dateTo || formatFilter || search.trim())
  const clearAllFilters = () => {
    setFilterCat('')
    setScoreStatus('')
    setFilterStar(0)
    setMinScore(0)
    setDateFrom('')
    setDateTo('')
    setFormatFilter('')
    setSearch('')
  }

  // 收藏：乐观更新列表与详情，失败时回滚提示
  const toggleFavorite = async (p: PhotoBrief) => {
    const next = !p.favorite
    setPhotos((prev) => prev.map((x) => x.id === p.id ? { ...x, favorite: next } : x))
    setDetail((d) => d && d.id === p.id ? { ...d, favorite: next } : d)
    setHistStats((s) => ({
      ...s,
      favorite: Math.max(0, s.favorite + (next ? 1 : -1)),
    }))
    try {
      const r = await api.toggleFavorite(p.id)
      if (r.favorite !== next) throw new Error(t("收藏状态未生效"))
      // 收藏视图里取消收藏 → 从当前列表移除
      if (view === 'favorite' && !next) refreshPhotos()
    } catch (e) {
      setPhotos((prev) => prev.map((x) => x.id === p.id ? { ...x, favorite: p.favorite } : x))
      notify(String(e), 'error')
    }
  }

  const toggleExclude = async (id: number) => {
    const isExcluded = excluded.has(id)
    const next = new Set(excluded)
    if (isExcluded) next.delete(id)
    else next.add(id)
    setExcluded(next)
    try {
      await api.setOverride({ photo_id: id, decision: isExcluded ? 'unset' : 'exclude' })
      refreshPhotos()
    } catch (e) {
      notify(String(e), 'error')
    }
  }

  // 相似组堆叠：展开时按需加载组内成员（避免列表里预载全部成员）
  const expandStack = async (groupId: string) => {
    if (expandedStack === groupId) { setExpandedStack(null); return }
    setExpandedStack(groupId)
    if (stackMembers[groupId]) return
    try {
      const g = await api.getGroup(groupId)
      setStackMembers((prev) => ({ ...prev, [groupId]: g.members }))
    } catch (e) {
      notify(String(e), 'error')
    }
  }

  // 堆叠中选择某张作为组内代表：持久化置顶（is_group_best）+ 勾选为导出候选。
  // 只改勾选不会移动顶部卡片，用户看到的就是「点了没反应」，所以这里必须写库并刷新列表。
  const chooseStackMember = async (groupId: string, member: PhotoBrief) => {
    const ids = new Set((stackMembers[groupId] || []).map((m) => m.id))
    ids.add(member.id)
    setSelected((prev) => {
      const next = new Set<number>()
      // 保留非本组的勾选
      prev.forEach((id) => { if (!ids.has(id)) next.add(id) })
      next.add(member.id)
      return next
    })
    setActiveId(member.id)
    api.getPhoto(member.id).then(applyDetail).catch(() => {})
    setExportMode('selected')
    try {
      await api.setGroupBest(groupId, member.id)
      // 本地即时更新，避免等轮询才看到「顶」换位置
      const mark = (p: PhotoBrief) => p.group_id === groupId
        ? { ...p, is_group_best: p.id === member.id ? 1 : 0 }
        : p
      setPhotos((prev) => prev.map(mark))
      setStackMembers((prev) => ({
        ...prev,
        [groupId]: (prev[groupId] || []).map(mark),
      }))
      notify(t("已将 {0} 设为该组代表并置顶", member.name))
    } catch (e) {
      notify(t("置顶失败：{0}", String(e)), 'error')
    }
  }

  // 右键菜单：查看详细信息（用已有 activeId 详情数据，未选中时先选中）
  const openInfo = (photo: PhotoBrief) => {
    setCtxMenu(null)
    setActiveId(photo.id)
    api.getPhoto(photo.id).then(applyDetail).catch((e) => notify(String(e), 'error'))
    setShowInfo(true)
  }

  // 全屏预览：按当前可见列表顺序左右切换
  const lightboxIndex = lightboxId == null ? -1 : photos.findIndex((p) => p.id === lightboxId)
  const resetView = useCallback(() => { setLightboxZoom(1); setLightboxPan({ x: 0, y: 0 }) }, [])
  const stepLightbox = (delta: number) => {
    if (lightboxIndex < 0 || photos.length === 0) return
    const next = (lightboxIndex + delta + photos.length) % photos.length
    setLightboxId(photos[next].id)
    resetView()
  }
  const zoomAt = (factor: number, clientX?: number, clientY?: number) => {
    setLightboxZoom((z) => {
      let next = Math.max(0.25, Math.min(8, z * factor))
      // 浮点累积（如 1.12 × 1/1.12）会让 next 停在 1.0000000000000002，
      // 钳回精确 1 才能可靠触发归位。
      if (Math.abs(next - 1) < 0.01) next = 1
      if (next <= 1) {
        // 缩回原始比例：平移失去意义，无条件归零，避免图片卡在拖动后的偏移位置。
        // 无论缩放来自滚轮（带坐标）还是按钮/键盘（无坐标），都必须归位。
        setLightboxPan({ x: 0, y: 0 })
      } else if (clientX != null && clientY != null) {
        // 以鼠标位置为中心缩放：调整 pan 使光标下的图像点保持不动。
        // 注意从 z=1 放大时也要走此分支，保留"指向哪里放大哪里"的原有手感。
        const rect = (document.querySelector('.lightbox-stage') as HTMLElement | null)?.getBoundingClientRect()
        if (rect) {
          const cx = clientX - rect.left - rect.width / 2
          const cy = clientY - rect.top - rect.height / 2
          setLightboxPan((p) => ({
            x: cx - (cx - p.x) * (next / z),
            y: cy - (cy - p.y) * (next / z),
          }))
        }
      }
      return next
    })
  }

  /** 全选当前已加载的照片（等同资源管理器的 Ctrl+A）。 */
  const selectAll = useCallback(() => {
    setSelected(new Set(photos.map((p) => p.id)))
  }, [photos])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // Ctrl+A：全选当前已加载的照片（资源管理器语义），
      // 输入框内不拦截，避免影响文本编辑。
      if ((e.ctrlKey || e.metaKey) && (e.key === 'a' || e.key === 'A')) {
        const el = document.activeElement
        const tag = el?.tagName || ''
        if (tag === 'INPUT' || tag === 'TEXTAREA' || (el as HTMLElement)?.isContentEditable) return
        if (lightboxId == null && !showInfo && !ctxMenu) {
          e.preventDefault()
          selectAll()
        }
        return
      }
      if (lightboxId == null && !showInfo && !ctxMenu) return
      if (e.key === 'Escape') {
        setLightboxId(null); setShowInfo(false); setCtxMenu(null)
      } else if (lightboxId != null) {
        if (e.key === 'ArrowRight') stepLightbox(1)
        if (e.key === 'ArrowLeft') stepLightbox(-1)
        if (e.key === '+' || e.key === '=') zoomAt(1.2)
        if (e.key === '-') zoomAt(1 / 1.2)
        if (e.key === '0') resetView()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [lightboxId, showInfo, ctxMenu, photos, resetView, selectAll])

  const startScan = async () => {
    try {
      setBusy(true)
      // 点击扫描 = 清空页面：清掉上一轮勾选/详情/排除状态，切到 source 视图
      // 否则换目录后 selected 里残留旧照片 id，导出数量会显示错。
      setSelected(new Set())
      setExcluded(new Set())
      setLocallyDone(new Set())
      setActiveId(null)
      setDetail(null)
      anchorIdRef.current = null
      setView('source')
      setFilterCat('')
      setScoreStatus('')
      setMinScore(0)
      await api.setConfig({
        source_dir: cfg?.source_dir,
        target_dir: effectiveTarget,
        copy_mode: cfg?.copy_mode,
        use_llm: cfg?.use_llm,
        llm_base_url: cfg?.llm_base_url,
        llm_model: cfg?.llm_model,
        llm_api_key: (cfg as any)?.llm_api_key,
        llm_top_n: cfg?.llm_top_n,
        llm_score_weight: cfg?.llm_score_weight,
      })
      await api.scan({ source_dir: cfg?.source_dir })
      setHideDoneStrip(false)
      setStep('score')
      notify(t("扫描已启动"))
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  /**
   * 重新评分：清空当前目录的旧本地评分后重算。
   *
   * 与「开始扫描」的区别：不重新扫描文件（照片已在库里）、不重复生成缩略图，
   * 只重跑 L1 算法 + L2 分类 + L3 融合。大模型点评缓存保留，不重复计费。
   */
  const startRescore = async () => {
    try {
      setBusy(true)
      setSelected(new Set())
      setExcluded(new Set())
      setLocallyDone(new Set())
      setActiveId(null)
      setDetail(null)
      anchorIdRef.current = null
      setView('source')
      setFilterCat('')
      setScoreStatus('')
      setMinScore(0)
      await api.rescore({ source_dir: cfg?.source_dir })
      setHideDoneStrip(false)
      setStep('score')
      notify(t("重新评分已启动，将使用最新算法重新计算"))
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  // 详情面板的单张 AI 点评：只点评当前照片，缓存命中时不重复计费
  // 详情面板的单张 AI 点评：只点评当前照片，缓存命中不重复计费。
  // 进度展示：单张点评 total=1，用全局进度条表达不出来，所以这里用
  // 「阶段文案 + 已耗时秒数」呈现，完成/失败后自动收起。
  const reviewOne = async (photoId: number) => {
    try {
      setBusy(true)
      const submittedAt = Date.now()
      await api.review({ photo_ids: [photoId], sort_ids: [photoId], detail: 'low' })
      setReviewing({ photoId, startedAt: submittedAt })
      // 后端要等轮到这张时才上报 photo_id；点击后先在对应缩略图上启动
      // 进度环，等待模型期间也有持续推进的百分比，而不是静态「AI」字样。
      animateThumb(photoId, 'review')
      notify(t("AI 点评已提交，正在等待模型返回…"))
      let seenRunning = false
      const poll = window.setInterval(async () => {
        try {
          const j = await api.getProgress()
          setJob(j)   // 关键：同步全局进度，界面上的阶段指示器才会动
          if (j.running) seenRunning = true
          // 后端线程刚启动时第一次轮询可能拿到上一轮任务的 done，
          // 必须等任务真正跑起来（或提交后超过 1.5s）才允许判定完成。
          if (!j.running && (seenRunning || Date.now() - submittedAt > 1500)) {
            window.clearInterval(poll)
            setReviewing(null)
            // 缓存命中时后端不会上报 photo_id，全局清理条件不成立；
            // 这里显式收尾，避免进度环永远停在 95%。
            clearThumbAll()
            reloadDetail()
            refreshPhotos()
            api.getStatus().then(setStatus).catch(() => {})
            if (j.stage === 'error') {
              notify(t("AI 点评失败：{0}", j.detail), 'error')
            } else {
              try {
                const d = JSON.parse(j.detail || '{}')
                notify(d.total
                  ? t("AI 点评完成（{0}/{1} 成功）", d.ok, d.total)
                  : t("AI 点评完成"))
              } catch { notify(t("AI 点评完成")) }
            }
          }
        } catch { /* 轮询失败继续等 */ }
      }, 700)
    } catch (e) {
      setReviewing(null)
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  /** 批量点评请求参数：mode=filter 按当前筛选结果，mode=selected 按勾选 id。 */
  const reviewPayload = useCallback((mode: 'filter' | 'selected') => ({
    photo_ids: mode === 'selected' ? Array.from(selected) : [],
    // 勾选顺序可能是乱的（Set 按点击时间），这里按缩略列表顺序重排，
    // 后端也会以这个顺序逐张点评，进度从上到下依次亮起。
    sort_ids: displayOrderRef.current,
    use_filter: mode === 'filter',
    scope: view === 'source' ? 'source' : view,
    category: filterCat || undefined,
    min_score: scoreFilter.min_score,
    max_score: scoreFilter.max_score,
    date_from: dateFrom || undefined,
    date_to: dateTo || undefined,
    formats: formatFilter || undefined,
    search: search.trim() || undefined,
    score_status: scoreStatus || undefined,
    detail: 'low',
  }), [selected, view, filterCat, scoreFilter, dateFrom, dateTo, formatFilter, search, scoreStatus])

  /** 打开批量点评确认框：先取将点评的张数（不启动任务、不计费）。 */
  const openBatchReview = async (mode: 'filter' | 'selected') => {
    if (!cfg?.llm_has_key) { setShowLlm(true); return }
    if (mode === 'selected' && selected.size === 0) {
      notify(t("请先勾选要点评的照片"), 'error')
      return
    }
    try {
      setBusy(true)
      const payload = reviewPayload(mode)
      const r = await api.reviewCount(payload)
      if (r.count === 0) { notify(t("没有符合当前条件的照片"), 'error'); return }
      setBatchReviewCount(r.count)
      setBatchReviewMode(r.mode)
      setBatchReviewPending(mode)
      setShowBatchReview(true)
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  /** 确认执行批量点评：复用全局 job 进度条，完成后刷新。 */
  const doBatchReview = async () => {
    try {
      setBusy(true)
      const submittedAt = Date.now()
      await api.review(reviewPayload(batchReviewPending))
      setShowBatchReview(false)
      notify(t("已提交 {0} 张点评，正在处理…", batchReviewCount))
      // 全局 job 轮询（每 900ms）会推进度；这里单独轮询检测结果完成
      let seenRunning = false
      const poll = window.setInterval(async () => {
        try {
          const j = await api.getProgress()
          setJob(j)
          if (j.running) seenRunning = true
          // 忽略提交瞬间拿到的上一轮任务结果
          if (!j.running && (seenRunning || Date.now() - submittedAt > 1500)) {
            window.clearInterval(poll)
            clearThumbAll()
            refreshPhotos()
            api.getStatus().then(setStatus).catch(() => {})
            if (j.stage === 'error') notify(t("AI 点评失败：{0}", j.detail), 'error')
            else {
              try {
                const d = JSON.parse(j.detail || '{}')
                notify(d.total ? t("AI 点评完成（{0}/{1} 成功）", d.ok, d.total) : t("AI 点评完成"))
              } catch { notify(t("AI 点评完成")) }
            }
          }
        } catch { /* 轮询失败继续等 */ }
      }, 800)
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  const openExport = async () => {
    try {
      // 按筛选条件导出：与列表使用同一套条件（分类/最低分/日期/格式/视图范围），
      // 所见即所得；按勾选导出时则用明确的 id 集合。
      const filterScope = view === 'source' ? 'source' : view
      const filterArgs = exportMode === 'filter' ? {
        category: filterCat || undefined,
        min_score: scoreFilter.min_score,
        max_score: scoreFilter.max_score,
        scope: filterScope,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        formats: formatFilter || undefined,
        search: search.trim() || undefined,
        score_status: scoreStatus || undefined,
      } : { scope: filterScope }
      const p = await api.exportPlan({
        target_dir: cfg?.target_dir || undefined,
        mode: cfg?.copy_mode,
        selected_ids: exportMode === 'selected' ? Array.from(selected) : undefined,
        // 按筛选条件导出时与列表堆叠展示一致：连拍组只导出组内最优；按勾选导出尊重逐张选择
        keep_only_best_in_group: exportMode === 'filter',
        ...filterArgs,
        raw_source_dir: rawSourceDir || undefined,
        raw_target_dir: rawTargetDir || undefined,
        preserve_structure: preserveStructure,
      })
      setPlan(p)
      setShowExport(true)
    } catch (e) {
      notify(String(e), 'error')
    }
  }

  const doExport = async () => {
    if (!plan) return
    try {
      setBusy(true)
      const filterScope = view === 'source' ? 'source' : view
      const filterArgs = exportMode === 'filter' ? {
        category: filterCat || undefined,
        min_score: scoreFilter.min_score,
        max_score: scoreFilter.max_score,
        scope: filterScope,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        formats: formatFilter || undefined,
        search: search.trim() || undefined,
        score_status: scoreStatus || undefined,
      } : { scope: filterScope }
      const r = await api.exportRun({
        target_dir: plan.target_dir!,
        mode: plan.mode,
        selected_ids: exportMode === 'selected' ? Array.from(selected) : undefined,
        keep_only_best_in_group: exportMode === 'filter',
        ...filterArgs,
        raw_source_dir: rawSourceDir || undefined,
        raw_target_dir: plan.raw_target_dir || undefined,
        preserve_structure: preserveStructure,
        write_sidecar: writeSidecar,
        write_reports: writeReports,
      })
      notify(
        t('导出成功：{0} 张照片', r.copied + r.moved)
        + (r.raw_copied ? t(' 和 {0} 张 RAW 底片', r.raw_copied) : '')
        + ((r.sidecars + (r.raw_sidecars || 0)) ? t('，XMP {0} 个', r.sidecars + (r.raw_sidecars || 0)) : '')
        + (r.failed ? t('，{0} 失败', r.failed) : '')
      )
      setHideDoneStrip(true)
      setShowExport(false)
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  /** 删除请求共用的筛选参数：与导出同一套（exportMode 决定范围）。 */
  const deleteArgs = useCallback(() => {
    const filterScope = view === 'source' ? 'source' : view
    const filters = exportMode === 'filter' ? {
      category: filterCat || undefined,
      min_score: scoreFilter.min_score,
      max_score: scoreFilter.max_score,
      scope: filterScope,
      date_from: dateFrom || undefined,
      date_to: dateTo || undefined,
      formats: formatFilter || undefined,
      search: search.trim() || undefined,
      score_status: scoreStatus || undefined,
      keep_only_best_in_group: true,
    } : { scope: filterScope, keep_only_best_in_group: false }
    return {
      ...filters,
      selected_ids: exportMode === 'selected' ? Array.from(selected) : undefined,
      delete_raw: deleteRaw,
      raw_source_dir: deleteRaw ? deleteRawDir || undefined : undefined,
    }
  }, [view, exportMode, filterCat, scoreFilter, dateFrom, dateTo, formatFilter, search, scoreStatus, selected, deleteRaw, deleteRawDir])

  /** 打开删除确认弹窗：先取清单（dry-run，不删任何文件）。 */
  const openDelete = async () => {
    try {
      setBusy(true)
      const p = await api.deletePlan(deleteArgs())
      setDeletePlan(p)
      setShowDelete(true)
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  /** 删除成功后清理本地状态并刷新列表。ids 为确定要移除的照片 id。 */
  const afterDeleted = useCallback((ids: number[]) => {
    const gone = new Set(ids)
    setSelected((prev) => new Set([...prev].filter((id) => !gone.has(id))))
    setExcluded((prev) => new Set([...prev].filter((id) => !gone.has(id))))
    setPhotos((prev) => prev.filter((p) => !gone.has(p.id)))
    if (activeId != null && gone.has(activeId)) { setActiveId(null); setDetail(null) }
    if (lightboxId != null && gone.has(lightboxId)) setLightboxId(null)
    refreshPhotos()
  }, [activeId, lightboxId, refreshPhotos])

  /** 执行批量物理删除（清单确认后）。 */
  const doDelete = async () => {
    if (!deletePlan) return
    try {
      setBusy(true)
      const r = await api.deleteRun({ ...deleteArgs(), confirm: true })
      notify(
        t('删除成功：{0} 张照片', r.deleted)
        + (r.raw_deleted ? t(' 和 {0} 张 RAW 底片', r.raw_deleted) : '')
        + (r.failed_count ? t('，{0} 失败', r.failed_count) : '')
      )
      afterDeleted(deletePlan.items.map((i) => i.photo_id))
      setShowDelete(false)
      setDeletePlan(null)
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  /** 全屏预览里的单张物理删除：带二次确认，底片目录沿用删除卡片里的设置。 */
  const deleteOne = async (p: PhotoBrief) => {
    if (!window.confirm(t("确定要永久删除「{0}」吗？此操作不可恢复、不进回收站。", p.name))) return
    try {
      setBusy(true)
      const r = await api.deleteRun({
        selected_ids: [p.id], scope: view === 'source' ? 'source' : view,
        keep_only_best_in_group: false,
        delete_raw: deleteRaw, raw_source_dir: deleteRaw ? deleteRawDir || undefined : undefined,
        confirm: true,
      })
      notify(
        t('已永久删除「{0}」', p.name)
        + (r.raw_deleted ? t(' 和 {0} 张 RAW 底片', r.raw_deleted) : '')
        + (r.failed_count ? t('，{0} 失败', r.failed_count) : '')
      )
      afterDeleted([p.id])
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  /** 全屏预览里评星覆写：直接写区间代表分，与详情面板同一通道。 */
  const setLightboxStar = async (p: PhotoBrief, star: number) => {
    const v = starToScore(star)
    try {
      await api.setOverride({ photo_id: p.id, total_score: v })
      notify(t("已覆写为 {0} 星（{1} 分）", star, v))
      refreshPhotos()
    } catch (e) {
      notify(String(e), 'error')
    }
  }

  // 相似组折叠：同组照片只显示一张顶部卡片（组内最优/最高分），
  // 展开时在卡片下方列出组内全部成员供选择。
  const displayPhotos = useMemo(() => {
    const byGroup = new Map<string, PhotoBrief[]>()
    for (const p of photos) {
      if (p.group_id && p.group_size > 1) {
        const arr = byGroup.get(p.group_id) || []
        arr.push(p)
        byGroup.set(p.group_id, arr)
      }
    }
    const seen = new Set<string>()
    const out: { photo: PhotoBrief; stack: PhotoBrief[] }[] = []
    for (const p of photos) {
      if (p.group_id && p.group_size > 1) {
        if (seen.has(p.group_id)) continue
        seen.add(p.group_id)
        const members = (byGroup.get(p.group_id) || []).slice().sort((a, b) =>
          (Number(b.is_group_best || 0) - Number(a.is_group_best || 0)) ||
          ((b.total || 0) - (a.total || 0)) || a.id - b.id
        )
        out.push({ photo: members[0], stack: members })
      } else {
        out.push({ photo: p, stack: [] })
      }
    }
    return out
  }, [photos])
  // 渲染期同步显示顺序，供稍后提交的点评请求使用（避免依赖数组引用后定义的变量）
  displayOrderRef.current = displayPhotos.map((d) => d.photo.id)

  /** 上一张收尾：进度定格 100%，短暂显示后移除，并记下「这张已评分」。 */
  const finishThumb = useCallback((id: number) => {
    if (thumbTick.current[id]) { window.clearInterval(thumbTick.current[id]); delete thumbTick.current[id] }
    if (thumbFade.current[id]) { window.clearTimeout(thumbFade.current[id]); delete thumbFade.current[id] }
    setThumbProgress((prev) => prev[id] ? { ...prev, [id]: { ...prev[id], pct: 100 } } : prev)
    setLocallyDone((prev) => prev.has(id) ? prev : new Set(prev).add(id))
    thumbFade.current[id] = window.setTimeout(() => {
      setThumbProgress((prev) => {
        const next = { ...prev }
        delete next[id]
        return next
      })
      delete thumbFade.current[id]
    }, 350)
  }, [])

  /** 所有进度环立即收起（任务结束/切换任务时）。 */
  const clearThumbAll = useCallback(() => {
    // 最后一张没有「下一张」来触发 finishThumb，这里补记已评分状态
    if (activeThumbIdRef.current != null) {
      const id = activeThumbIdRef.current
      setLocallyDone((prev) => prev.has(id) ? prev : new Set(prev).add(id))
    }
    Object.values(thumbTick.current).forEach((t) => window.clearInterval(t))
    Object.values(thumbFade.current).forEach((t) => window.clearTimeout(t))
    thumbTick.current = {}
    thumbFade.current = {}
    activeThumbIdRef.current = null
    setThumbProgress({})
  }, [])

  /**
   * 把进度环切到某张卡片：先让上一张收尾，然后新卡片的百分比在 3 秒内
   * 从 0 平滑涨到 95% 并保持，直到下一张上报或任务结束。
   * 这样无论轮询间隔多长，用户随时都能看到「正在处理」的那张卡片上的进度。
   */
  const animateThumb = useCallback((id: number, kind: ThumbProgress['kind']) => {
    // 同一张的「开始」与「完成」两次上报只播一次动画
    if (activeThumbIdRef.current === id && thumbTick.current[id]) return
    activeThumbIdRef.current = id
    Object.keys(thumbTick.current).forEach((k) => {
      if (Number(k) !== id) finishThumb(Number(k))
    })
    if (thumbTick.current[id]) window.clearInterval(thumbTick.current[id])
    if (thumbFade.current[id]) window.clearTimeout(thumbFade.current[id])
    const startedAt = Date.now()
    const RAMP = 3000
    setThumbProgress((prev) => ({ ...prev, [id]: { pct: 0, kind } }))
    thumbTick.current[id] = window.setInterval(() => {
      const pct = Math.min(95, Math.round(((Date.now() - startedAt) / RAMP) * 95))
      setThumbProgress((prev) => prev[id] ? { ...prev, [id]: { ...prev[id], pct } } : prev)
    }, 80)
  }, [finishThumb])

  // 后端逐张上报：analyze 的 detail 是文件名，llm 的 detail 是 photo_id=N。
  // 只有 (stage, done, detail) 都变了才是一次新上报，避免轮询重复触发动画。
  useEffect(() => {
    const active = job.running && (job.stage === 'analyze' || job.stage === 'llm')
    if (!active) {
      // 单张点评缓存命中时后端不上报 photo_id，lastThumbKey 一直为空；
      // 只要前端自己开过动画（activeThumbIdRef 有值）也要收尾，
      // 否则进度环会永远停在 95%。
      if (lastThumbKey.current || activeThumbIdRef.current != null) {
        clearThumbAll()
        lastThumbKey.current = ''
      }
      return
    }
    const key = `${job.stage}|${job.done}|${job.detail}`
    if (!job.detail || key === lastThumbKey.current) return
    lastThumbKey.current = key

    let id: number | null = null
    if (job.stage === 'llm') {
      const m = /photo_id=(\d+)/.exec(job.detail)
      if (m) id = Number(m[1])
    } else {
      // 失败上报会是「跳过 xxx.JPG」，去掉前缀后再按文件名/相对路径匹配
      const name = job.detail.replace(/^跳过\s*/, '')
      id = photos.find((p) => p.name === name)?.id
        ?? photos.find((p) => p.rel_path.toLowerCase().endsWith(`/${name.toLowerCase()}`))?.id
        ?? null
    }
    // 完成后上报的是同一个 photo_id，activeThumbIdRef 已去重，不会重启动画
    if (id != null) animateThumb(id, job.stage === 'llm' ? 'review' : 'score')
  }, [job.running, job.stage, job.done, job.detail, photos, animateThumb, clearThumbAll])

  // 卸载时清掉所有动画计时器
  useEffect(() => () => {
    Object.values(thumbTick.current).forEach((t) => window.clearInterval(t))
    Object.values(thumbFade.current).forEach((t) => window.clearTimeout(t))
  }, [])

  /**
   * 卡片选择：交互语义与 Windows 资源管理器一致。
   *
   * - 普通点击：单选（清空其它，只留这一张），并把它设为区间锚点；
   * - Ctrl+点击：加选/取消这一张，不影响其它，锚点移到这一张；
   * - Shift+点击：选中锚点到目标之间的**连续区间**（替换已有勾选）；
   * - Ctrl+Shift+点击：在已有勾选基础上**追加**一段连续区间；
   * - Ctrl+A：全选当前已加载的照片。
   *
   * 区间按当前列表的可见顺序计算；堆叠卡片以折叠后显示的那张为准。
   */
  const handleCardSelect = (id: number, e: ReactMouseEvent) => {
    const order = displayPhotos.map((d) => d.photo.id)
    const targetIdx = order.indexOf(id)
    if (targetIdx < 0) { toggleSelect(id); return }

    const anchor = anchorIdRef.current
    const anchorIdx = anchor == null ? -1 : order.indexOf(anchor)

    // 区间两端都必须在当前可见列表里，否则退化为单选
    if (e.shiftKey && anchorIdx >= 0) {
      const [from, to] = anchorIdx <= targetIdx ? [anchorIdx, targetIdx] : [targetIdx, anchorIdx]
      const range = order.slice(from, to + 1)
      setSelected((prev) => {
        const next = new Set(prev)
        // Shift+点击 = 替换为该区间；Ctrl+Shift+点击 = 追加该区间
        if (!e.ctrlKey && !e.metaKey) next.clear()
        range.forEach((rid) => next.add(rid))
        return next
      })
      setActiveId(id)
      return
    }

    if (e.ctrlKey || e.metaKey) {
      // Ctrl+点击：加选/取消，锚点移到这一张
      toggleSelect(id)
      anchorIdRef.current = id
      return
    }

    // 普通点击：单选并重设锚点
    setSelected(new Set([id]))
    setActiveId(id)
    anchorIdRef.current = id
  }

  const currentTemplate = useMemo(() => {
    if (!cfg || !detail?.category) return null
    return cfg.templates[detail.category] || null
  }, [cfg, detail])

  const progressPct = job.total ? Math.round((job.done / job.total) * 100) : 0
  const lastResult = useMemo<Record<string, any> | null>(() => {
    if (!job.detail || !job.detail.startsWith('{')) return null
    try { return JSON.parse(job.detail) } catch { return null }
  }, [job.detail])

  return (
    <div className="app">
      {/* ============ app bar ============ */}
      <header className="appbar">
        <div className="brand">
          <span className="brand-mark" />
          <span className="brand-name">PhotoCurator</span>
          <span className="brand-sub">{t("影像筛选工作台")}</span>
        </div>
        <div className="appbar-div" />
        <div className="batch">
          {status?.source_root ? (
            <>{t("批次")}<b>{status.source_root.split(/[\\/]/).slice(-1)[0]}</b> · {status.db.photos} {t('张')}</>
          ) : (
            t("未选择源目录")
          )}
        </div>
        <div className="appbar-actions">
          <button
            className={`lang-btn${lang === 'en' ? ' is-en' : ''}`}
            onClick={toggleLang}
            title={t('切换语言')}
            aria-label={t('切换语言')}
          >{lang === 'zh' ? '中' : 'EN'}</button>
          <button className="icon-btn" onClick={() => setShowSpec(true)} title={t("设计规范")} aria-label={t("设计规范")}><Icon name="spec" /></button>
          <button
            className="icon-btn"
            aria-pressed={theme === 'dark'}
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
            title={theme === 'light' ? t("切换到暗色主题") : t("切换到浅色主题")}
            aria-label={theme === 'light' ? t("切换到暗色主题") : t("切换到浅色主题")}
          >
            <Icon name={theme === 'light' ? 'moon' : 'sun'} />
          </button>
        </div>
      </header>

      <div className="workspace">
        {/* ============ rail ============ */}
        <nav className="rail">
          <div className="rail-title">{t("工作流")}</div>
          {STEPS.map((s) => (
            <button
              key={s.key}
              className={`step${s.danger ? ' danger' : ''}`}
              aria-current={step === s.key ? 'step' : undefined}
              onClick={() => {
                setStep(s.key)
                navClickUntil.current = Date.now() + 900
                document.getElementById(s.target)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
              }}
            >
              <span className="step-no">{s.no}</span>
              <span className="step-title">{t(s.title)}</span>
              <span className="step-desc">{t(s.desc)}</span>
            </button>
          ))}
          <div className="rail-note">
            <strong>{t("运行状态")}</strong><br />
            {t('在线模型')} {(status?.cost?.model || cfg?.llm_model || t("未配置")).replace(/^MiniMax-/, '')}<br />
            {t('本地增强')} {(() => {
              const le = status?.local_enhance
              if (le?.enabled) return t("已启用（{0} 个模型 · 融合）", le.ready_metrics.length)
              if (le?.pending_metrics?.length) return t("已勾选待安装（{0} 个）", le.pending_metrics.length)
              return t("未启用（可选）")
            })()}<br />
            {t('评分模式')} {status?.score_mode === 'percentile' ? t("批内分位（相对）") : t("绝对分（不随批次变化）")}<br />
            {t('分类器')} {status?.classifier_status.clip_available ? 'CLIP' : t("启发式")}<br />
            {t('已点评')} {status?.db.llm_reviews ?? 0} {t('张')}
          </div>
        </nav>

        {/* ============ stage ============ */}
        <main className="stage">
          {/* --- 01 源与目标 --- */}
          <section className="section" id="setup">
            <div className="sec-head">
              <span className="sec-kicker">01</span>
              <h2 className="sec-title">{t("源与目标")}</h2>
              <span className="sec-note">{t("默认输出到源目录下的 like/")}</span>
            </div>
            <p className="hint">{t("选择待筛选的照片目录。默认输出到源目录下的")}<code>like/</code>{t("；\n              目标目录与复制/移动方式在第 04 步「筛选导出」中设置。")}</p>
            <div className="setup-grid">
              <div>
                <label className="field-label" htmlFor="src">{t("源目录")}</label>
                <div className="path-row">
                  <input
                    id="src" className="path-input" value={cfg?.source_dir || ''}
                    placeholder="D:\Photos\2026"
                    onChange={(e) => setCfg((c) => c ? { ...c, source_dir: e.target.value } : c)}
                  />
                  <button className="btn btn-sm" onClick={async () => {
                    const p = await pickFolder()
                    if (p) setCfg((c) => c ? { ...c, source_dir: p } : c)
                    else notify(t("未能打开目录选择窗口"), 'error')
                  }}>{t("浏览")}</button>
                </div>
              </div>
              <div>
                <span className="field-label">{t("大模型")}</span>
                <label className="switch-wrap">
                  <span className="switch">
                    <input
                      type="checkbox" checked={!!cfg?.use_llm}
                      onChange={(e) => setCfg((c) => c ? { ...c, use_llm: e.target.checked } : c)}
                    />
                    <span />
                  </span>
                  {t('使用大模型做语义点评')}
                  {cfg?.llm_has_key ? t("（已配置 Key）") : t("（未配置 Key）")}
                </label>
              </div>
            </div>

            <div className="control-row" style={{ marginTop: 24 }}>
              <button className="btn btn-primary" onClick={startScan} disabled={busy || !cfg?.source_dir}>{t("开始扫描")}</button>
              <button
                className="btn"
                onClick={startRescore}
                disabled={busy || !cfg?.source_dir}
                title={t("清空当前目录的旧评分并用最新算法重新评分（不重新扫描文件，大模型点评缓存保留）")}
              >{t("重新评分")}</button>
              <button className="btn" onClick={() => setShowLlm(true)}>{t("大模型设置")}</button>
              <button className="btn" onClick={() => setShowScoring(true)} title={t("评分基准、AI 权重与本地模型权重")}>{t("评分模式")}</button>
              <button className="btn btn-quiet" onClick={async () => {
                try {
                  const h = await api.llmHealth()
                  notify(h.ok ? t("端点可用：{0}", h.models?.slice(0, 3).join(', ') ?? '') : t("端点异常：{0}", h.error ?? ''), h.ok ? 'ok' : 'error')
                } catch (e) { notify(String(e), 'error') }
              }}>{t("检测端点")}</button>
            </div>
          </section>

          {/* --- 02/03 评分与筛选 --- */}
          <section className="section" id="score">
            <div className="sec-head">
              <span className="sec-kicker">02 · 03</span>
              <h2 className="sec-title">{t("扫描 · 评分 · 筛选")}</h2>
              <span className="sec-note">{photoTotal} {t('张')}{view === 'source' ? t("（当前目录）") : view === 'favorite' ? t("收藏") : t("历史评分")}</span>
            </div>

            {/* 视图切换：历史评分（默认）/ 收藏 / 当前扫描结果 */}
            <div className="control-row view-switch" style={{ margin: '4px 0 12px' }}>
              <button
                className="chip" aria-pressed={view === 'history'}
                onClick={() => setView('history')}
              >{t("历史评分")}<span className="chip-count">{histStats.scored}</span></button>
              <button
                className="chip" aria-pressed={view === 'favorite'}
                onClick={() => setView('favorite')}
              ><Icon name="heart" size={14} />{t("收藏")}<span className="chip-count">{histStats.favorite}</span></button>
              <button
                className="chip" aria-pressed={view === 'source'}
                onClick={() => setView('source')}
              >{t("当前扫描")}</button>
              <span className="view-hint">{t("启动默认显示历史评分，点击「开始扫描」切换到本次结果")}</span>
            </div>

            {job.running && (
              <div className="progress-line">
                <div className="progress"><i style={{ width: `${progressPct}%` }} /></div>
                <span className="progress-txt">
                  {t(STAGE_LABELS[job.stage] || job.stage)} {job.done}/{job.total} {progressPct}%
                  {job.detail ? ` · ${job.detail}` : ''}
                </span>
                <button className="btn btn-sm" onClick={() => api.stop()}>{t("中止")}</button>
              </div>
            )}

            {!job.running && job.stage === 'done' && lastResult && !hideDoneStrip && (
              <div className="done-strip">
                {t('完成')}：{t('扫描')} {lastResult.scanned ?? 0} {t('张')} · {t('评分')} {lastResult.scored ?? 0} {t('张')} ·
                {t('分类')} {lastResult.classified ?? 0} {t('张')} · {t('相似组')} {lastResult.groups ?? 0} ·
                {t('用时')} {Number(lastResult.elapsed || 0).toFixed(1)}s
              </div>
            )}
            {!job.running && job.stage === 'error' && (
              <div className="error-strip">{t('处理失败：{0}', job.detail)}</div>
            )}

            <div className="control-row" style={{ margin: '16px 0' }}>
              <div className="chips">
                <button className="chip" aria-pressed={filterCat === ''} onClick={() => setFilterCat('')}>{t("全部")}<span className="chip-count">{photoTotal}</span>
                </button>
                {Object.entries(cfg?.categories || {}).map(([k, label]) => (
                  <button
                    key={k} className="chip" aria-pressed={filterCat === k}
                    onClick={() => setFilterCat(filterCat === k ? '' : k)}
                  >
                    {tl(label)}<span className="chip-count">{catCounts[k] || 0}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="filter-bar">
              <div className="filter-group">
                <label className="field-label" style={{ margin: 0 }}>{t("最低分")}</label>
                <input
                  type="range" min={0} max={100} value={minScore}
                  onChange={(e) => setMinScore(Number(e.target.value))}
                  style={{ width: 140 }}
                />
                <span className="progress-txt">{minScore}</span>
                {minScore > 0 && (
                  <button className="btn btn-sm btn-quiet" onClick={() => setMinScore(0)}>{t("清除")}</button>
                )}
              </div>

              <div className="filter-group">
                <label className="field-label" style={{ margin: 0 }}>{t("评分状态")}</label>
                <select
                  className="path-input status-select"
                  value={scoreStatus}
                  onChange={(e) => setScoreStatus(e.target.value)}
                  aria-label={t("按评分状态筛选")}
                >
                  <option value="">{t("全部")}</option>
                  <option value="unscored">{t("未评分")}</option>
                  <option value="local">{t("已本地评分")}</option>
                  <option value="ai">{t("已AI评分")}</option>
                </select>
              </div>

              <div className="filter-group">
                <button
                  className={`btn btn-sm advanced-trigger${showAdvanced ? ' is-open' : ''}${hasActiveFilter ? ' has-active' : ''}`}
                  aria-expanded={showAdvanced}
                  onClick={() => setShowAdvanced((v) => !v)}
                ><Icon name="filter" size={14} /> {t('高级筛选')}{hasActiveFilter && <i className="adv-dot" />}<Icon name="caret" size={13} className={showAdvanced ? 'flip' : ''} /></button>
              </div>

              <div className="sort-bar">
                <label className="field-label" style={{ margin: 0 }}>{t("排序")}</label>
                <select
                  className="select" value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
                >
                  <option value="total">{t("按分数")}</option>
                  <option value="name">{t("按名称")}</option>
                  <option value="size">{t("按大小")}</option>
                  <option value="taken">{t("按拍摄时间")}</option>
                </select>
                <button
                  className="btn btn-sm btn-quiet sort-dir"
                  title={sortDir === 'desc' ? t("当前：降序，点击切换为升序") : t("当前：升序，点击切换为降序")}
                  onClick={() => setSortDir(sortDir === 'desc' ? 'asc' : 'desc')}
                ><Icon name={sortDir === 'desc' ? 'sortDown' : 'sortUp'} size={14} /> {sortDir === 'desc' ? t("降序") : t("升序")}</button>
                <button
                  className="btn btn-sm btn-quiet"
                  disabled={photos.length === 0} onClick={selectAll}
                  title={t("全选当前已加载的照片（Ctrl+A）")}
                >{t("全选")}</button>
                <button
                  className="btn btn-sm btn-quiet"
                  disabled={selected.size === 0} onClick={clearSelection}
                >{t('取消全选')}{selected.size > 0 ? ` (${selected.size})` : ''}</button>
                <span
                  className="select-hint"
                  role="note"
                  title={t("选择操作：单击=单选 · Ctrl+单击=加选 · Shift+单击=选区间 · Ctrl+Shift+单击=追加区间")}
                >?</span>
                <span className="review-menu">
                  <button
                    className="btn btn-sm btn-review review-trigger"
                    disabled={busy || job.running || (photoTotal === 0 && selected.size === 0)}
                    onClick={() => setShowReviewMenu((v) => !v)}
                    title={t("批量 AI 点评（已点评的走缓存，不重复计费）")}
                  ><Icon name="sparkle" size={14} />{t("一键 AI 点评")}<Icon name="caret" size={13} /></button>
                  {showReviewMenu && (
                    <>
                      <div className="menu-backdrop" onClick={() => setShowReviewMenu(false)} />
                      <div className="review-pop">
                        <button
                          className="review-option"
                          disabled={busy || job.running || photoTotal === 0}
                          onClick={() => { setShowReviewMenu(false); void openBatchReview('filter') }}
                          title={t("对当前筛选结果做 AI 点评")}
                        >
                          <span>{t("按筛选结果")}</span>
                          <small>{photoTotal} {t('张')}</small>
                        </button>
                        <button
                          className="review-option"
                          disabled={busy || job.running || selected.size === 0}
                          onClick={() => { setShowReviewMenu(false); void openBatchReview('selected') }}
                          title={t("对勾选的照片做 AI 点评")}
                        >
                          <span>{t("按勾选照片")}</span>
                          <small>{selected.size > 0 ? t("已勾选 {0} 张", selected.size) : t("未勾选")}</small>
                        </button>
                      </div>
                    </>
                  )}
                </span>
              </div>
            </div>

            {showAdvanced && (
              <div className="filter-bar filter-bar-advanced">
                <div className="filter-group star-filter">
                  <label className="field-label" style={{ margin: 0 }}>{t("星级")}</label>
                  <div className="star-chips">
                    {[0, 1, 2, 3, 4, 5].map((n) => (
                      <button
                        key={n}
                        className={`chip star-chip${filterStar === n ? ' is-on' : ''}`}
                        aria-pressed={filterStar === n}
                        title={n === 0 ? t("不限星级") : t("{0}（{1}–{2} 分）", starText(n), n === 1 ? 0 : (n - 1) * 20 + 1, n * 20)}
                        onClick={() => setFilterStar(n)}
                      >{n === 0 ? t("全部") : starText(n)}</button>
                    ))}
                  </div>
                </div>

                <div className="filter-group search-filter">
                  <label className="field-label" style={{ margin: 0 }}>{t("文件名")}</label>
                  <div className="search-box">
                    <span className="search-icon"><Icon name="search" size={15} /></span>
                    <input
                      className="path-input search-input" value={search}
                      placeholder={t("输入文件名模糊搜索，如 DSC_9485")}
                      onChange={(e) => setSearch(e.target.value)}
                      aria-label={t("按文件名搜索")}
                    />
                    {search && (
                      <button className="btn btn-sm btn-quiet" onClick={() => setSearch('')}>{t("清除")}</button>
                    )}
                  </div>
                </div>

                <div className="filter-group">
                  <label className="field-label" style={{ margin: 0 }}>{t("拍摄日期")}</label>
                  <input
                    className="path-input date-input" type="date" value={dateFrom}
                    onChange={(e) => setDateFrom(e.target.value)}
                    aria-label={t("开始日期")}
                  />
                  <span className="date-sep">{t("至")}</span>
                  <input
                    className="path-input date-input" type="date" value={dateTo}
                    onChange={(e) => setDateTo(e.target.value)}
                    aria-label={t("结束日期")}
                  />
                  {(dateFrom || dateTo) && (
                    <button className="btn btn-sm btn-quiet"
                      onClick={() => { setDateFrom(''); setDateTo('') }}>{t("清除")}</button>
                  )}
                </div>

                <div className="filter-group format-group">
                  <label className="field-label" style={{ margin: 0 }}>{t("格式")}</label>
                  <div className="format-menu">
                    <button
                      className="btn btn-sm format-trigger"
                      onClick={() => setShowFormatMenu((v) => !v)}
                    >{formatFilter
                        ? formatFilter.split(',').map((f) => f.toUpperCase()).join(' / ')
                        : t("全部格式")}
                      <Icon name="caret" size={13} /></button>
                    {showFormatMenu && (
                      <>
                        <div className="menu-backdrop" onClick={() => setShowFormatMenu(false)} />
                        <div className="format-pop">
                          {FORMAT_OPTIONS.map((f) => {
                            const list = formatFilter ? formatFilter.split(',') : []
                            const on = list.includes(f.value)
                            return (
                              <label key={f.value} className="format-item">
                                <input
                                  type="checkbox" checked={on}
                                  onChange={() => {
                                    const next = on
                                      ? list.filter((x) => x !== f.value)
                                      : [...list, f.value]
                                    setFormatFilter(next.join(','))
                                  }}
                                />
                                <span>{t(f.label)}</span>
                              </label>
                            )
                          })}
                          <button className="btn btn-sm btn-quiet format-clear"
                            onClick={() => setFormatFilter('')}>{t("全部格式")}</button>
                        </div>
                      </>
                    )}
                  </div>
                </div>
              </div>
            )}

            {photos.length === 0 ? (
              hasActiveFilter ? (
                <div className="empty empty-filter">
                  <div className="empty-title">{t("当前筛选条件下没有照片")}</div>
                  <div className="empty-sub">{t("照片已经扫描完成，只是没有符合当前筛选条件的结果。可以清除筛选后再看。")}</div>
                  <button className="btn btn-sm" onClick={clearAllFilters}>{t("清除全部筛选")}</button>
                </div>
              ) : (
                <div className="empty">{t("尚无照片。请在第 01 步选择源目录并点击「开始扫描」。")}</div>
              )
            ) : (
              <div className="photo-grid">
                {displayPhotos.map(({ photo: p, stack }) => {
                  const prog = thumbProgress[p.id]
                  const singleReviewing = reviewing?.photoId === p.id
                  const working = !!prog || singleReviewing ||
                    (job.running && job.stage === 'analyze' && job.detail === p.name)
                  const status = prog
                    ? (prog.kind === 'review' ? t("AI 点评中…") : t("评分中…"))
                    : singleReviewing ? t("AI 点评中…")
                      : p.total != null || locallyDone.has(p.id)
                        ? t("已评分")
                        : working ? t("评分中…")
                          : job.running && job.stage === 'scan' ? t("发现中") : t("待评分")
                  const grouped = stack.length > 1
                  const isOpen = grouped && expandedStack === p.group_id
                  return (
                  <article
                    key={p.id}
                    className={`photo${grouped ? ' is-stack' : ''}`}
                    data-selected={selected.has(p.id)}
                    data-excluded={excluded.has(p.id)}
                    data-working={working || undefined}
                    title={t("单击勾选 · Ctrl+单击加选 · Shift+单击选区间 · Ctrl+Shift+单击追加区间 · 双击全屏预览")}
                    onClick={(e) => handleCardSelect(p.id, e)}
                    onDoubleClick={(e) => {
                      e.stopPropagation()
                      setLightboxId(p.id)
                      resetView()
                    }}
                    onContextMenu={(e) => {
                      e.preventDefault()
                      setCtxMenu({ x: e.clientX, y: e.clientY, photo: p })
                    }}
                  >
                    <div className="photo-frame">
                      {/* 堆叠底层：错开露出 2 张，形成卡片叠放效果 */}
                      {grouped && <span className="stack-layer stack-layer-2" />}
                      {grouped && <span className="stack-layer stack-layer-1" />}
                      <img src={p.thumb_url} alt={p.name} loading="lazy" />
                      {prog && (
                        <div className="thumb-progress" data-kind={prog.kind} aria-label={t("{0}进度 {1}%", prog.kind === 'review' ? 'AI 点评' : '评分', prog.pct)}>
                          <svg viewBox="0 0 52 52" aria-hidden="true">
                            <circle className="tp-track" cx="26" cy="26" r="20" />
                            <circle
                              className="tp-bar" cx="26" cy="26" r="20"
                              strokeDasharray={2 * Math.PI * 20}
                              strokeDashoffset={2 * Math.PI * 20 * (1 - prog.pct / 100)}
                            />
                          </svg>
                          <span className="tp-text">{prog.pct}<small>%</small></span>
                        </div>
                      )}
                      {singleReviewing && !prog && (
                        <div className="thumb-progress is-waiting" data-kind="review" aria-label={t("AI 点评中")}>
                          <svg viewBox="0 0 52 52" aria-hidden="true">
                            <circle className="tp-track" cx="26" cy="26" r="20" />
                            <circle className="tp-spin" cx="26" cy="26" r="20" />
                          </svg>
                          <span className="tp-text tp-ai">AI</span>
                        </div>
                      )}
                      <button
                        className={`fav-btn${p.favorite ? ' is-fav' : ''}`}
                        title={p.favorite ? t("取消收藏") : t("收藏")}
                        aria-label={p.favorite ? t("取消收藏") : t("收藏")}
                        onClick={(e) => { e.stopPropagation(); toggleFavorite(p) }}
                      ><Icon name={p.favorite ? 'heartFill' : 'heart'} size={16} /></button>
                      <span className="photo-check">{selected.has(p.id) && <Icon name="check" size={13} />}</span>
                      {grouped && (
                        <button
                          className={`stack-flag${isOpen ? ' is-open' : ''}`}
                          title={t("展开相似组，选择导出哪一张")}
                          onClick={(e) => { e.stopPropagation(); expandStack(p.group_id!) }}
                        ><Icon name="stack" size={12} /> {stack.length} {t('张相似')}<Icon name="caret" size={12} className={isOpen ? 'flip' : ''} /></button>
                      )}
                      {/* 底部遮罩：状态与分数收敛到同一层，避免四角元素互相打架 */}
                      <span className="photo-scrim" />
                      <span className="photo-score">
                        {p.total != null ? (
                          <>
                            <span className="photo-stars" data-star={scoreToStar(p.total)}>
                              {starText(scoreToStar(p.total))}
                            </span>
                            <span className="photo-score-num">{Math.round(p.total)}</span>
                          </>
                        ) : '—'}
                      </span>
                      <span className="photo-status" data-state={working ? 'working' : (p.total != null || locallyDone.has(p.id)) ? 'done' : 'pending'}>
                        {status}
                      </span>
                    </div>
                    <div className="photo-meta">
                      <div className="photo-name" title={p.rel_path}>{p.name}</div>
                      <div className="photo-sub">
                        {p.source_missing && (
                          <span className="badge badge-warn" title={t("原图已被移动或删除，详情大图会显示缓存缩略图")}>{t("原图缺失")}</span>
                        )}
                        {p.category && (
                          <span className="badge badge-accent">
                            {tl(cfg?.categories[p.category] || p.category)}
                          </span>
                        )}
                        {p.width && <span>{p.width}×{p.height}</span>}
                      </div>
                    </div>
                    {isOpen && (
                      <div className="stack-tray" onClick={(e) => e.stopPropagation()}>
                        <div className="stack-tray-head">
                          {t('相似组')} · {stack.length} {t('张')}（{t('点击缩略图可置顶')}）
                          <button className="icon-btn" onClick={() => setExpandedStack(null)} aria-label={t("收起相似组")}><Icon name="close" size={14} /></button>
                        </div>
                        <div className="stack-tray-items">
                          {(stackMembers[p.group_id!] || stack).map((m) => (
                            <button
                              key={m.id}
                              className={`stack-item${selected.has(m.id) ? ' is-picked' : ''}${m.id === p.id ? ' is-top' : ''}`}
                              title={t("{0} · {1} 分{2}", m.name, m.total != null ? Math.round(m.total) : '—', m.id === p.id ? t('（当前顶部）') : '')}
                              onClick={() => chooseStackMember(p.group_id!, m)}
                              onContextMenu={(e) => {
                                e.preventDefault(); e.stopPropagation()
                                setCtxMenu({ x: e.clientX, y: e.clientY, photo: m })
                              }}
                            >
                              <img src={m.thumb_url} alt={m.name} loading="lazy" />
                              {selected.has(m.id) && <i className="stack-item-check">✓</i>}
                              <span>{m.total != null ? Math.round(m.total) : '—'}</span>
                            </button>
                          ))}
                        </div>
                        <div className="stack-tray-foot">{t("点击某张：置顶为该组代表并作为导出候选")}</div>
                      </div>
                    )}
                  </article>
                  )
                })}
              </div>
            )}
            {photos.length > 0 && photos.length < photoTotal && (
              <div className="load-more-row">
                <button className="btn" onClick={loadMore}>
                  {t('加载更多')}（{t('已显示')} {photos.length} / {photoTotal}）
                </button>
              </div>
            )}
          </section>

          {/* --- 04 导出 --- */}
          <section className="section" id="export">
            <div className="sec-head">
              <span className="sec-kicker">04</span>
              <h2 className="sec-title">{t("筛选导出")}</h2>
              <span className="sec-note">{t("先 dry-run 预览，再执行")}</span>
            </div>

            {/* 导出卡片：输出方式 + 选取范围 + 目标目录 + 预览 */}
            <div className="export-card">
              <div className="export-card-row">
                <div className="export-field">
                  <span className="field-label">{t("输出方式")}</span>
                  <div className="segment">
                    <button
                      aria-pressed={cfg?.copy_mode === 'copy'}
                      onClick={() => setCfg((c) => c ? { ...c, copy_mode: 'copy' } : c)}
                    >{t("复制")}</button>
                    <button
                      aria-pressed={cfg?.copy_mode === 'move'}
                      onClick={() => setCfg((c) => c ? { ...c, copy_mode: 'move' } : c)}
                    >{t("移动")}</button>
                  </div>
                </div>
                  <div className="export-field">
                    <span className="field-label">{t("选取范围")}</span>
                    <div className="export-mode">
                      <button
                        className="chip" aria-pressed={exportMode === 'filter'}
                        onClick={() => setExportMode('filter')}
                      >{t("按筛选条件")}</button>
                      <button
                        className="chip" aria-pressed={exportMode === 'selected'}
                        disabled={selected.size === 0}
                        onClick={() => setExportMode('selected')}
                      >{t('按勾选照片')} ({selected.size})</button>
                    </div>
                  </div>
                </div>

              <div className="export-card-row">
                <div className="export-field">
                  <span className="field-label">{t("目标目录")}</span>
                  <div className="target-row">
                    <input
                      id="dst-export" className="path-input" value={effectiveTarget}
                      onChange={(e) => setCfg((c) => c ? { ...c, target_dir: e.target.value } : c)}
                    />
                    <button className="btn btn-sm" onClick={async () => {
                      const p = await pickFolder()
                      if (p) setCfg((c) => c ? { ...c, target_dir: p } : c)
                      else notify(t("未能打开目录选择窗口"), 'error')
                    }}>{t("浏览")}</button>
                  </div>
                </div>
              </div>

              {/* 目录层级：默认平铺导出，照片直接落在目标目录根下 */}
              <div className="export-card-row">
                <label className="check-opt">
                  <input
                    type="checkbox"
                    checked={preserveStructure}
                    onChange={(e) => setPreserveStructure(e.target.checked)}
                  />
                  <span>{t("保留源目录层级")}<em>{t("如 P0/DSC_1111.JPG；不勾选则所有照片平铺在目标目录")}</em></span>
                </label>
              </div>

              {/* RAW 底片：照片与底片一起导出，但分别落到不同目录 */}
              <div className="export-card-row raw-export-row">
                <div className="export-field" style={{ flex: 1 }}>
                  <span className="field-label">{t("RAW 底片来源目录（可选）")}</span>
                  <div className="target-row">
                    <input
                      className="path-input" value={rawSourceDir}
                      placeholder={t("默认与扫描路径一致 —— 按主文件名匹配，如 DSC_0001.JPG → DSC_0001.NEF")}
                      onChange={(e) => { rawSourceTouched.current = true; setRawSourceDir(e.target.value) }}
                    />
                    <button className="btn btn-sm" onClick={async () => {
                      const p = await pickFolder()
                      if (p) { rawSourceTouched.current = true; setRawSourceDir(p) }
                      else notify(t("未能打开目录选择窗口"), 'error')
                    }}>{t("浏览")}</button>
                    {rawSourceDir && (
                      <button className="btn btn-sm btn-quiet" onClick={() => { rawSourceTouched.current = true; setRawSourceDir('') }}>{t("清除")}</button>
                    )}
                  </div>
                </div>
                <div className="export-field" style={{ flex: 1 }}>
                  <span className="field-label">{t("底片目标目录")}</span>
                  <div className="target-row">
                    <input
                      className="path-input" value={rawTargetDir}
                      placeholder={t("留空则导出到照片目录的 RAW 子目录（{0}\\RAW）", effectiveTarget || '未设置')}
                      onChange={(e) => setRawTargetDir(e.target.value)}
                      disabled={!rawSourceDir}
                    />
                    <button className="btn btn-sm" disabled={!rawSourceDir} onClick={async () => {
                      const p = await pickFolder()
                      if (p) setRawTargetDir(p)
                      else notify(t("未能打开目录选择窗口"), 'error')
                    }}>{t("浏览")}</button>
                    {rawTargetDir && (
                      <button className="btn btn-sm btn-quiet" onClick={() => setRawTargetDir('')}>{t("清除")}</button>
                    )}
                  </div>
                </div>
              </div>
              <div className="export-hint" style={{ marginTop: -8, marginBottom: 14 }}>{t("设置来源目录后，")}<b>{t("照片与同名 RAW 底片会在同一次导出中一起生成")}</b>{t("，但分别进入照片目标目录与底片目标目录；底片始终复制（不会移入回收站）。勾选 XMP 后底片也会写 sidecar，按 Lightroom 约定命名为")}<b>{t("同名 .xmp")}</b>{t("（如 DSC_0001.NEF → DSC_0001.xmp），拖进 LR 即可看到星级/关键词/点评。")}</div>

              {/* 附带文件：XMP sidecar 与 report 由用户勾选 */}
              <div className="export-card-row export-options-row">
                <label className="check-opt">
                  <input type="checkbox" checked={writeSidecar} onChange={(e) => setWriteSidecar(e.target.checked)} />
                  <span>{t("导出 XMP 描述文件")}<em>{t("每张照片的评分/点评 sidecar")}</em></span>
                </label>
                <label className="check-opt">
                  <input type="checkbox" checked={writeReports} onChange={(e) => setWriteReports(e.target.checked)} />
                  <span>{t("导出 report 报告")}<em>report.csv / report.json</em></span>
                </label>
              </div>

              {cfg?.copy_mode === 'move' && (
                <div className="warn-strip" style={{ margin: '0 0 14px' }}>
                  <span className="warn-icon"><Icon name="warning" size={16} /></span>
                  <div><b>{t("移动模式不可逆。")}</b>{t("原图在复制校验通过后被移入 Windows 回收站，\n                  可从回收站还原，但清空回收站后无法恢复。建议先用复制模式筛选。")}</div>
                </div>
              )}

              <div className="export-card-foot">
                <p className="hint" style={{ margin: 0, flex: 1 }}>
                  {exportMode === 'filter'
                    ? t('导出{0}列表中符合当前筛选条件的照片{1}；与列表所见一致，连拍组只导出组内最优的一张。', scopeLabel, filterDesc ? t('（{0}）', filterDesc) : '')
                    : t("只导出已勾选的 {0} 张（不受筛选条件与连拍组去重限制，人工排除的除外）。", selected.size)}
                </p>
                <button className="btn btn-primary" onClick={openExport}>{t("预览导出清单")}</button>
              </div>
            </div>
          </section>

          {/* --- 05 物理删除 --- */}
          <section className="section" id="delete">
            <div className="sec-head">
              <span className="sec-kicker danger">05</span>
              <h2 className="sec-title">{t("物理删除")}</h2>
              <span className="sec-note">{t("不可逆 · 不进回收站")}</span>
            </div>
            <div className="export-card delete-card">
              <div className="warn-strip" style={{ margin: 0 }}>
                <span className="warn-icon"><Icon name="warning" size={16} /></span>
                <div><b>{t("此操作永久删除磁盘文件，不进回收站，无法恢复。")}</b>{t("范围与导出一致：按当前筛选条件或按勾选照片。请务必先「预览删除清单」核对。")}</div>
              </div>
              <div className="export-card-row">
                <div className="export-field">
                  <span className="field-label">{t("删除范围（同上）")}</span>
                  <div className="export-mode">
                    <button
                      className="chip" aria-pressed={exportMode === 'filter'}
                      onClick={() => setExportMode('filter')}
                    >{t("按筛选条件")}</button>
                    <button
                      className="chip" aria-pressed={exportMode === 'selected'}
                      disabled={selected.size === 0}
                      onClick={() => setExportMode('selected')}
                    >{t('按勾选照片')} ({selected.size})</button>
                  </div>
                </div>
                <div className="export-field">
                  <label className="check-opt">
                    <input type="checkbox" checked={deleteRaw} onChange={(e) => setDeleteRaw(e.target.checked)} />
                    <span>{t("同时删除 RAW 底片")}<em>{t("按主文件名在下方目录匹配")}</em></span>
                  </label>
                </div>
              </div>
              {deleteRaw && (
                <div className="export-card-row">
                  <div className="export-field" style={{ flex: 1 }}>
                    <span className="field-label">{t("RAW 底片目录（必填）")}</span>
                    <div className="target-row">
                      <input
                        className="path-input" value={deleteRawDir}
                        placeholder={t("默认与扫描路径一致 —— 只删除此目录内与主文件名匹配的底片")}
                        onChange={(e) => { deleteRawDirTouched.current = true; setDeleteRawDir(e.target.value) }}
                      />
                      <button className="btn btn-sm" onClick={async () => {
                        const p = await pickFolder()
                        if (p) { deleteRawDirTouched.current = true; setDeleteRawDir(p) }
                        else notify(t("未能打开目录选择窗口"), 'error')
                      }}>{t("浏览")}</button>
                      {deleteRawDir && (
                        <button className="btn btn-sm btn-quiet" onClick={() => { deleteRawDirTouched.current = true; setDeleteRawDir('') }}>{t("清除")}</button>
                      )}
                    </div>
                  </div>
                </div>
              )}
              <div className="export-card-foot">
                <p className="hint" style={{ margin: 0, flex: 1 }}>
                  {exportMode === 'filter'
                    ? t('将删除{0}列表中符合当前筛选条件的照片{1}。', scopeLabel, filterDesc ? t('（{0}）', filterDesc) : '')
                    : t("将删除已勾选的 {0} 张照片。", selected.size)}
                  {deleteRaw ? t(" 底片仅在填了目录且按文件名匹配到时一并删除。") : ''}
                </p>
                <button className="btn btn-danger" onClick={openDelete} disabled={busy}>{t("预览删除清单")}</button>
              </div>
            </div>
          </section>
        </main>

        {/* ============ inspector ============ */}
        <aside className="inspector" ref={inspectorRef}>
          {!detail ? (
            <div className="empty">{t("选中左侧任意照片")}<br />{t("查看四维明细、扣分原因与后期建议")}</div>
          ) : (
            <>
              <div className="insp-preview" data-fallback={previewFallback || undefined}>
                <img
                  key={`${detail.id}-${previewFallback ? 'thumb' : 'full'}`}
                  src={`/api/${previewFallback ? 'thumb' : 'preview'}/${detail.id}`}
                  alt={detail.rel_path}
                  onError={() => setPreviewFallback(true)}
                />
                {previewFallback && (
                  <div className="preview-fallback">
                    <Icon name="warning" size={13} />{t("原图缺失或无法解码，当前显示缓存缩略图")}<button className="btn btn-sm" onClick={() => setPreviewFallback(false)}>{t("重试原图")}</button>
                  </div>
                )}
              </div>
              <div className="insp-head">
                <div className="insp-title">
                  {detail.rel_path.split(/[\\/]/).pop()}
                  <span className="insp-id" title={t("记录 ID：同名文件可能来自不同目录，是不同照片")}>#{detail.id}</span>
                </div>
                <div className="insp-sub" title={detail.rel_path}>
                  <span className="insp-relpath">{detail.rel_path}</span> · {detail.width}×{detail.height} · {detail.format?.toUpperCase()}
                  {detail.exif.camera ? ` · ${detail.exif.camera}` : ''}
                  {detail.exif.focal_length ? ` · ${detail.exif.focal_length}mm` : ''}
                </div>
                <div className="insp-actions">
                  <button className="btn btn-sm" onClick={() => setShowInfo(true)}>{t("详细信息")}</button>
                  <button className="btn btn-sm" onClick={() => { setLightboxId(detail.id); resetView() }}>{t("全屏预览")}</button>
                  <button
                    className="btn btn-sm btn-primary"
                    disabled={busy || reviewing?.photoId === detail.id}
                    onClick={() => cfg?.llm_has_key ? reviewOne(detail.id) : setShowLlm(true)}
                    title={cfg?.llm_has_key ? t("用大模型点评并按当前权重更新四维评分与总分") : t("未配置 Key，点击前往设置")}
                  >
                    {reviewing?.photoId === detail.id
                      ? t("点评中 {0}%", thumbProgress[detail.id]?.pct ?? 0)
                      : detail.llm_review ? t("重新 AI 点评") : t("AI 点评")}
                  </button>
                </div>
              </div>

              {/* 单张点评进度：阶段文案 + 实时耗时（单张任务没有可用的百分比） */}
              {reviewing?.photoId === detail.id && (() => {
                const pct = thumbProgress[detail.id]?.pct ?? 0
                return (
                <div className="review-progress">
                  <div className="review-bar"><i style={{ width: `${pct}%` }} /></div>
                  <div className="review-txt">
                    <span className="review-stage">
                      {job.stage === 'llm'
                        ? (elapsed < 3 ? t("正在上传图片…") : t("模型正在分析这张照片…"))
                        : t("准备中…")}
                    </span>
                    <span className="review-pct">{pct}%</span>
                    <span className="review-elapsed">{t('已等待')} {elapsed}s</span>
                  </div>
                  <div className="review-note">{t("大模型单张通常需要 10~50 秒，期间可继续浏览其它照片。")}</div>
                </div>
                )
              })()}

              <div className="insp-section">
                <div className="insp-label">{t("总分")}</div>
                <div className="total-score">
                  <ScoreRing score={detail.total} />
                  <div className="total-side">
                    <span className="total-stars" data-star={scoreToStar(detail.total)}>
                      {detail.total != null ? starText(scoreToStar(detail.total)) : '☆☆☆☆☆'}
                    </span>
                    <span className="total-den">{t("满分 100")}</span>
                    <span className="total-badges">
                      {detail.score_source === 'llm_blend' && (
                        <span className="badge badge-accent" title={t("总分与四维已按大模型/本地权重融合")}>
                          <Icon name="sparkle" size={11} />{t("AI 参与评分")}</span>
                      )}
                      {detail.category && (
                        <span className="badge badge-accent">
                          {tl(cfg?.categories[detail.category] || detail.category)}
                        </span>
                      )}
                    </span>
                  </div>
                </div>
              </div>

              <div className="insp-section">
                <div className="insp-label">{t("四维明细")}<span className="insp-label-note">{t("低于 50 标橙 · 75 以上标绿")}</span></div>
                {DIM_KEYS.every((k) => detail.dims[k] == null) ? (
                  <div className="dims-empty">{t("该照片由旧版评分生成，未保存四维明细。点击「重新评分」即可补全。")}</div>
                ) : (
                <div className="dims">
                  {DIM_KEYS.map((k) => {
                    const v = detail.dims[k] ?? 0
                    return (
                      <div className="dim-row" key={k} data-tier={dimTier(v)}>
                        <span className="dim-name">{tl(cfg?.dimensions[k] || k)}</span>
                        <span className="dim-bar"><i style={{ width: `${Math.round(v * 100)}%` }} /></span>
                        <span className="dim-val">{Math.round(v * 100)}</span>
                      </div>
                    )
                  })}
                </div>
                )}
                {currentTemplate && (
                  <div className="weights" style={{ marginTop: 16, gridTemplateColumns: 'repeat(2,1fr)', gap: 12 }}>
                    {DIM_KEYS.map((k) => (
                      <div key={k}>
                        <div style={{ fontSize: 11, color: 'var(--text-3)' }}>{tl(cfg?.dimensions[k] || k)}</div>
                        <div className="weight-val" style={{ fontSize: 18 }}>
                          {Math.round((currentTemplate.weights[k] || 0) * 100)}<small>%</small>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {detail.reasons.length > 0 && (
                <div className="insp-section">
                  <div className="insp-label">{t("扣分原因")}</div>
                  <ul className="reasons">
                    {detail.reasons.map((r, i) => <li key={i}>{tl(r)}</li>)}
                  </ul>
                </div>
              )}

              {detail.llm_review && (
                <div className="insp-section">
                  <div className="insp-label">{t("AI 点评")}</div>
                  <div className="comment">{pickText(detail.llm_review.comment, detail.llm_review.comment_en)}</div>
                  {detail.llm_review.issues && detail.llm_review.issues.length > 0 && (
                    <ul className="reasons" style={{ marginTop: 10 }}>
                      {detail.llm_review.issues.map((r, i) => (
                        <li key={i}>{pickText(r, detail.llm_review?.issues_en?.[i])}</li>
                      ))}
                    </ul>
                  )}
                  <div className="insp-sub" style={{ marginTop: 10 }}>
                    tokens {detail.llm_tokens.prompt}↑ {detail.llm_tokens.completion}↓
                  </div>
                </div>
              )}

              <div className="insp-section">
                <div className="insp-label">{t("后期建议")}</div>
                {detail.suggestions.length === 0 && !detail.llm_review ? (
                  <div style={{ fontSize: 12, color: 'var(--text-3)' }}>{t("暂无建议")}</div>
                ) : (
                  <div className="suggest">
                    {(detail.llm_review?.post_process || []).map((s, i) => (
                      <div className="suggest-item" key={`llm-${i}`}>
                        <div className="suggest-param">{s.tool} · {pickText(s.param, s.param_en)}</div>
                        <div className="suggest-value">{pickText(s.value, s.value_en)}</div>
                      </div>
                    ))}
                    {detail.suggestions.map((s, i) => (
                      <div className="suggest-item" key={`local-${i}`}>
                        <div className="suggest-param">{t('本地规则')} · {tl(s.param)}</div>
                        <div className="suggest-value">{tl(s.value)}</div>
                        <div className="suggest-reason">{tl(s.reason)}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="insp-section">
                <div className="insp-label">{t("人工覆写")}</div>
                <div className="override-row">
                  <select
                    className="select" value={detail.decision || 'unset'}
                    onChange={async (e) => {
                      await api.setOverride({ photo_id: detail.id, decision: e.target.value })
                      reloadDetail()
                    }}
                  >
                    <option value="unset">{t("未指定")}</option>
                    <option value="keep">{t("强制保留")}</option>
                    <option value="exclude">{t("强制排除")}</option>
                  </select>
                  <select
                    className="select" value={detail.category || ''}
                    onChange={async (e) => {
                      await api.setOverride({
                        photo_id: detail.id, decision: detail.decision || 'unset',
                        category: e.target.value || undefined,
                      })
                      reloadDetail()
                    }}
                  >
                    <option value="">{t("保持原判类别")}</option>
                    {Object.entries(cfg?.categories || {}).map(([k, v]) => (
                      <option key={k} value={k}>{tl(v)}</option>
                    ))}
                  </select>
                </div>
                <div className="override-row star-override" style={{ marginTop: 8 }}>
                  <span className="insp-sub">{t("星级")}</span>
                  <span className="star-picker" role="group" aria-label={t("覆写星级")}>
                    {[1, 2, 3, 4, 5].map((n) => (
                      <button
                        key={n}
                        className={`star-pick-btn${n <= scoreToStar(detail.total) ? ' is-on' : ''}`}
                        title={t("覆写为 {0} 星（{1} 分）", n, starToScore(n))}
                        aria-label={t("{0} 星", n)}
                        onClick={async () => {
                          try {
                            const v = starToScore(n)
                            await api.setOverride({
                              photo_id: detail.id, decision: detail.decision || 'unset',
                              category: detail.category || undefined, total_score: v,
                            })
                            notify(t("已覆写为 {0} 星（{1} 分）", n, v))
                            reloadDetail()
                          } catch (e) { notify(String(e), 'error') }
                        }}
                      >★</button>
                    ))}
                  </span>
                  <span className="insp-sub" style={{ flex: 1 }}>
                    {detail.total != null
                      ? t("当前 {0} 星（{1} 分）", scoreToStar(detail.total), Math.round(detail.total))
                      : t("未评分")}
                  </span>
                </div>
                <div className="override-row" style={{ marginTop: 8 }}>
                  <input
                    className="path-input" type="number" min={0} max={100}
                    style={{ width: 100 }} value={scoreOverride}
                    placeholder={t("总分")}
                    onChange={(e) => setScoreOverride(e.target.value)}
                  />
                  <span className="insp-sub" style={{ flex: 1 }}>{t("0–100 分，覆写后排序/导出按此分数")}</span>
                  <button
                    className="btn btn-sm btn-primary" disabled={!scoreOverride}
                    onClick={async () => {
                      const v = Number(scoreOverride)
                      if (!Number.isFinite(v) || v < 0 || v > 100) {
                        notify(t("分数需在 0–100 之间"), 'error'); return
                      }
                      try {
                        await api.setOverride({
                          photo_id: detail.id, decision: detail.decision || 'unset',
                          category: detail.category || undefined, total_score: v,
                        })
                        notify(t("总分已覆写为 {0}", v))
                        reloadDetail()
                      } catch (e) { notify(String(e), 'error') }
                    }}
                  >{t("覆写分数")}</button>
                  {detail.total != null && (
                    <button className="btn btn-sm btn-quiet"
                      onClick={async () => {
                        try {
                          // 用 null 清除覆写：后端会把 assessments 分数恢复到算法值需重算，
                          // 这里直接触发一次单张重评不可行，改为提示用户重新扫描。
                          await api.setOverride({
                            photo_id: detail.id, decision: detail.decision || 'unset',
                            category: detail.category || undefined,
                          })
                          notify(t("已清除分数覆写记录，重新扫描可恢复算法分"))
                          reloadDetail()
                        } catch (e) { notify(String(e), 'error') }
                      }}
                    >{t("清除")}</button>
                  )}
                </div>
              </div>
            </>
          )}
        </aside>
      </div>

      {/* ============ status bar ============ */}
      <footer className="statusbar">
        <div className="status-item">{t("照片")}<b>{status?.db.photos ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">{t("已评分")}<b>{status?.db.scored ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">{t("已分类")}<b>{status?.db.classified ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">{t("相似组")}<b>{status?.db.groups ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">{t("已点评")}<b>{status?.db.llm_reviews ?? 0}</b></div>
        <div className="status-right">
          <div className="status-item">{t("已选")}<b>{selected.size}</b></div>
          <div className="status-item">{t("排除")}<b>{excluded.size}</b></div>
        </div>
      </footer>

      {/* ============ 导出弹窗 ============ */}
      {showExport && plan && (
        <div className="modal-backdrop" onClick={() => setShowExport(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">{t("导出清单预览")}</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowExport(false)} aria-label={t("关闭")}><Icon name="close" size={15} /></button>
            </div>
            <div className="modal-body">
              <p className="hint">{t("目标")}<strong>{plan.target_dir}</strong>{t("· 方式")}<strong>{plan.mode === 'move' ? t("移动（原图入回收站）") : t("复制")}</strong>
                {' '}· {t('共')} <strong>{plan.count}</strong> {t('张')} · {plan.total_size_mb} MB
                {' '}· {t('目录结构')} <strong>{preserveStructure ? t("保留源目录层级") : t("平铺（直接落在目标目录）")}</strong>
                {plan.raw_count > 0 && <>{t("· 底片")}<strong>{plan.raw_count}</strong>{t("张 →")}<strong>{plan.raw_target_dir}</strong>{t("（与照片分开）")}</>}
                {' '}· XMP {writeSidecar ? t("导出") : t("不导出")}{plan.raw_count > 0 && writeSidecar ? t("（照片 + 底片）") : ''} · {t('报告')} {writeReports ? t("导出") : t("不导出")}
              </p>
              {rawSourceDir && plan.raw_missing.length > 0 && (
                <div className="warn-strip" style={{ marginTop: 0, marginBottom: 12 }}>
                  <span className="warn-icon"><Icon name="warning" size={16} /></span>
                  <div><b>{plan.raw_missing.length} {t('张照片未找到同名底片')}</b>{t("（不影响照片导出）。")}</div>
                </div>
              )}
              {plan.conflicts.length > 0 && (
                <div className="warn-strip" style={{ marginTop: 0, marginBottom: 16 }}>
                  <span className="warn-icon"><Icon name="warning" size={16} /></span>
                  <div><b>{plan.conflicts.length} {t('个同名文件')}</b>{t("将被自动加后缀保存，不会覆盖已有文件。")}</div>
                </div>
              )}
              <table className="table">
                <thead><tr><th>{t("文件")}</th><th>{t("类别")}</th><th style={{ textAlign: 'right' }}>{t("总分")}</th></tr></thead>
                <tbody>
                  {plan.items.slice(0, 60).map((it) => (
                    <tr key={it.photo_id}>
                      <td>
                        {it.dst_rel || it.rel_path}
                        {it.dst_rel && it.dst_rel !== it.rel_path && (
                          <span className="raw-tag" style={{ marginLeft: 6 }}>{t('来自')} {it.rel_path}</span>
                        )}
                      </td>
                      <td>{it.category ? tl(cfg?.categories[it.category] || it.category) : '—'}</td>
                      <td className="num">{Math.round(it.total)}</td>
                    </tr>
                  ))}
                  {plan.raw_items.slice(0, 60).map((it) => (
                    <tr key={`raw-${it.photo_id}`} className="raw-row">
                      <td>{it.rel_path} <span className="raw-tag">{t("RAW 底片")}</span></td>
                      <td>—</td>
                      <td className="num">—</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {plan.items.length > 60 && (
                <div style={{ marginTop: 12, fontSize: 12, color: 'var(--text-3)' }}>
                  {t('其余')} {plan.items.length - 60} {t('张省略')}
                </div>
              )}
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={() => setShowExport(false)}>{t("取消")}</button>
              <button className="btn btn-primary" onClick={doExport} disabled={busy || plan.count === 0}>
                {t('执行导出')}（{plan.count} {t('张')}）
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 物理删除确认弹窗 ============ */}
      {showDelete && deletePlan && (
        <div className="modal-backdrop" onClick={() => setShowDelete(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">{t("确认物理删除")}</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowDelete(false)} aria-label={t("关闭")}><Icon name="close" size={15} /></button>
            </div>
            <div className="modal-body">
              <div className="warn-strip" style={{ marginTop: 0 }}>
                <span className="warn-icon"><Icon name="warning" size={16} /></span>
                <div><b>{t('即将永久删除')} {deletePlan.count} {t('张照片')}{deletePlan.raw_count > 0 ? t(" 和 {0} 张 RAW 底片", deletePlan.raw_count) : ''}（{deletePlan.total_size_mb} MB）。</b>{t("不进回收站，无法恢复。")}</div>
              </div>
              {deletePlan.raw_missing.length > 0 && (
                <div className="warn-strip" style={{ marginTop: 0 }}>
                  <span className="warn-icon"><Icon name="warning" size={16} /></span>
                  <div>{deletePlan.raw_missing.length} {t('张照片未匹配到底片，将只删除照片。')}</div>
                </div>
              )}
              <table className="table">
                <thead><tr><th>{t("文件")}</th><th>{t("类型")}</th><th style={{ textAlign: 'right' }}>{t("大小")}</th></tr></thead>
                <tbody>
                  {deletePlan.items.slice(0, 60).map((it) => (
                    <tr key={`p-${it.photo_id}`}>
                      <td>{it.rel_path}</td><td>{t("照片")}</td>
                      <td className="num">{(it.size / 1024 / 1024).toFixed(2)} MB</td>
                    </tr>
                  ))}
                  {deletePlan.raw_items.slice(0, 60).map((it) => (
                    <tr key={`r-${it.photo_id}`} className="raw-row">
                      <td>{it.rel_path} <span className="raw-tag">{t("RAW 底片")}</span></td>
                      <td>{t("底片")}</td><td className="num">{(it.size / 1024 / 1024).toFixed(2)} MB</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {deletePlan.count > 60 && (
                <div style={{ marginTop: 12, fontSize: 12, color: 'var(--text-3)' }}>
                  {t('其余')} {deletePlan.count - 60} {t('张省略')}
                </div>
              )}
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={() => setShowDelete(false)}>{t("取消")}</button>
              <button className="btn btn-danger" onClick={doDelete} disabled={busy || deletePlan.count === 0}>
                {t('永久删除')}（{deletePlan.count} {t('张')}）
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 批量 AI 点评确认弹窗 ============ */}
      {showBatchReview && (
        <div className="modal-backdrop" onClick={() => setShowBatchReview(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">{t("一键 AI 点评")}</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowBatchReview(false)} aria-label={t("关闭")}><Icon name="close" size={15} /></button>
            </div>
            <div className="modal-body">
              <div className="warn-strip">{t("即将对")}<b>{batchReviewCount} {t('张')}</b>{t('照片调用大模型点评')}
                （{batchReviewPending === 'selected' ? t("按勾选照片") : t("按当前筛选结果")}）。
                {t('已点评过的照片会命中缓存，')}<b>{t("不会重复计费")}</b>{t("；点评结果会按当前权重融合进四维评分与总分。")}</div>
              <p className="hint" style={{ marginTop: 12 }}>{t("点评在后台进行，顶部进度条会显示实时进度，完成后列表自动刷新。可以中途点「中止」。")}</p>
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={() => setShowBatchReview(false)}>{t("取消")}</button>
              <button className="btn btn-primary" onClick={doBatchReview} disabled={busy || batchReviewCount === 0}>
                {t('开始点评')}（{batchReviewCount} {t('张')}）
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 大模型设置弹窗 ============ */}
      {showLlm && cfg && (
        <div className="modal-backdrop" onClick={() => setShowLlm(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">{t("大模型设置")}</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowLlm(false)} aria-label={t("关闭")}><Icon name="close" size={15} /></button>
            </div>
            <div className="modal-body">
              <div style={{ marginBottom: 20 }}>
                <label className="field-label">{t("服务商预设")}</label>
                <select
                  className="select" style={{ width: '100%', height: 38 }}
                  value=""
                  onChange={(e) => {
                    const p = cfg.presets.find((x) => x.base_url === e.target.value)
                    if (p) setCfg((c) => c ? { ...c, llm_base_url: p.base_url, llm_model: p.model } : c)
                  }}
                >
                  <option value="">{t("选择预设…")}</option>
                  {cfg.presets.map((p) => (
                    <option key={p.base_url} value={p.base_url}>{p.label} — {p.model}</option>
                  ))}
                </select>
              </div>
              <div style={{ marginBottom: 16 }}>
                <label className="field-label">Base URL</label>
                <input
                  className="path-input" style={{ width: '100%' }} value={cfg.llm_base_url}
                  onChange={(e) => setCfg((c) => c ? { ...c, llm_base_url: e.target.value } : c)}
                />
              </div>
              <div style={{ marginBottom: 16 }}>
                <label className="field-label">{t("模型")}</label>
                <input
                  className="path-input" style={{ width: '100%' }} value={cfg.llm_model}
                  onChange={(e) => setCfg((c) => c ? { ...c, llm_model: e.target.value } : c)}
                />
              </div>
              <div style={{ marginBottom: 18 }}>
                <div className="insp-sub">{t("AI 评分权重与本地模型权重已移到顶部「评分模式」按钮中统一设置。")}</div>
              </div>
              {/* ---- 本地评分增强：主体构图 / 睁眼度 / U²-Net / pyiqa ---- */}
              <div style={{ marginBottom: 18, padding: 12, border: '1px solid var(--border, #ddd)', borderRadius: 8 }}>
                <div className="field-label" style={{ marginBottom: 8 }}>{t("本地评分增强")}</div>
                <label className="remember-key" style={{ marginBottom: 8 }}>
                  <input type="checkbox" checked={cfg.use_subject_detection}
                    onChange={(e) => setCfg((c) => c ? { ...c, use_subject_detection: e.target.checked } : c)} />
                  <span>{t("人像构图 + 闭眼检测（YuNet，零新增依赖，默认开）")}</span>
                </label>
                <label className="remember-key" style={{ marginBottom: 8 }}>
                  <input type="checkbox" checked={cfg.use_rembg}
                    onChange={(e) => setCfg((c) => c ? { ...c, use_rembg: e.target.checked } : c)} />
                  <span>{t('U²-Net 主体分割')}（{cfg.rembg_status?.available ? t("已就绪") : t("打包版未含，源码环境可用")}）</span>
                </label>
                {/* ---- 本地模型自主下载：列表 + 勾选启用 ---- */}
                <div className="local-model-box">
                  <div className="local-model-head">
                    <span className="field-label" style={{ margin: 0 }}>{t("本地画质模型")}</span>
                    <span className={`local-model-badge ${localModels?.models.some((m) => m.active) ? 'on' : ''}`}>
                      {(() => {
                        const on = (localModels?.models || []).filter((m) => m.active)
                        if (!on.length) return t("未启用")
                        // 多个模型同时启用时显示数量（权重在「评分模式」里调）
                        return on.length === 1 ? on[0].name : t("{0} 个模型 · 融合", on.length)
                      })()}
                    </span>
                  </div>
                  <div className="local-model-list">
                    {(localModels?.models || []).map((m) => {
                      const busy = localModels?.job.running && localModels.job.model_id === m.id
                      return (
                        <div key={m.id} className={`local-model-item ${m.active ? 'is-active' : ''}`}>
                          <label className="local-model-row">
                            <input type="checkbox"
                              checked={m.active}
                              disabled={!m.installed || !!localModels?.job.running}
                              onChange={async (e) => {
                                const want = e.target.checked
                                try {
                                  await api.activateLocalModel(m.id, want)
                                  const r = await api.localModels()
                                  setLocalModels(r)
                                  setCfg((c) => c ? {
                                    ...c,
                                    use_pyiqa: r.active_metrics.length > 0,
                                    pyiqa_metric: r.active_metrics[0] || c.pyiqa_metric,
                                  } : c)
                                  // 提示语要说清楚「这个模型」停用了，而不是笼统地说
                                  // 整个本地画质模型停用了 —— 多个模型可同时启用，
                                  // 取消其中一个并不影响其余的。
                                  const others = r.active_metrics.length
                                  notify(want
                                    ? t('已启用 {0}{1}', m.name, others > 1 ? t('（共 {0} 个模型，按权重融合）', others) : '')
                                    : others > 0
                                      ? t("已停用 {0}，其余模型仍启用", m.name)
                                      : t("已停用 {0}，本地画质模型已全部关闭", m.name))
                                } catch (err) { notify(String(err), 'error') }
                              }} />
                            <span className="local-model-name">{m.name}</span>
                            <span className="local-model-size">{t('约')} {m.size_mb}MB</span>
                            <span className={`local-model-state ${m.installed ? 'ready' : ''}`}>
                              {m.active ? t("使用中") : m.installed ? t("已下载") : t("未下载")}
                            </span>
                          </label>
                          <div className="local-model-desc">{m.desc}</div>
                          {!m.installed && !busy && (
                            <button className="btn local-model-download"
                              disabled={!!localModels?.job.running}
                              onClick={async () => {
                                try {
                                  await api.localModels() // 刷新以清除旧错误
                                  await api.clearLocalModelError()
                                  await api.installLocalModel(m.id)
                                  const r = await api.localModels()
                                  setLocalModels(r)
                                  notify(t("开始下载 {0}，可在此查看进度…", m.name))
                                } catch (err) { notify(String(err), 'error') }
                              }}>
                              {t('下载')}{m.name.includes('CLIP') ? t("（较大）") : ''}{t('并自动启用')}
                            </button>
                          )}
                          {busy && (
                            <div className="local-model-progress">
                              <div className="local-model-progress-top">
                                <span>{localModels?.job.stage}</span>
                                <b>{localModels?.job.pct}%</b>
                              </div>
                              <div className="local-model-track"><i style={{ width: `${localModels?.job.pct}%` }} /></div>
                              <div className="local-model-detail">{localModels?.job.detail}</div>
                              <button className="btn local-model-cancel" onClick={async () => {
                                try { await api.cancelLocalModel() } catch (err) { notify(String(err), 'error') }
                              }}>{t("取消下载")}</button>
                            </div>
                          )}
                        </div>
                      )
                    })}
                    {!localModels?.models.length && <div className="insp-sub">{t("加载中…")}</div>}
                  </div>

                  {localModels?.job.error && !localModels.job.running && (
                    <div className="local-model-error">
                      <span>{t('上次下载失败：')}{localModels.job.error}</span>
                      <button className="local-model-error-dismiss" onClick={async () => {
                        try {
                          await api.clearLocalModelError()
                          setLocalModels(await api.localModels())
                        } catch (err) { notify(String(err), 'error') }
                      }}>{t("知道了")}</button>
                    </div>
                  )}

                  <div className="insp-sub" style={{ marginTop: 6 }}>{t("首次下载约 200MB 运行环境 + 模型权重，永久保存在本机；下载完成后自动启用。")}<b>{t("可同时勾选多个模型")}</b>{t("，默认等权取平均；各模型权重可在「评分模式」里调整。\n                    某个模型失败不影响其余，与本地画质算子融合后参与评分。")}</div>
                </div>
              </div>
              <div>
                <label className="field-label">API Key</label>
                <input
                  className="path-input" style={{ width: '100%' }} type="password"
                  value={(cfg as any).llm_api_key || ''}
                  placeholder={cfg.llm_has_key ? t("已配置（留空则保持不变）") : 'sk-...'}
                  onChange={(e) => setCfg((c) => c ? { ...c, llm_api_key: e.target.value } : c)}
                />
                <label className="remember-key" style={{ marginTop: 10 }}>
                  <input type="checkbox" checked={rememberKey}
                    onChange={(e) => setRememberKey(e.target.checked)} />
                  <span>{t("记住 API Key（写入本机配置，重启后 AI 点评可直接用）")}</span>
                </label>
                <div className="insp-sub" style={{ marginTop: 6 }}>
                  {rememberKey
                    ? t("Key 将以 0600 权限保存在本机 ~/.photocurator/settings.json，不会上传或写入数据库。")
                    : t("默认仅保存在服务端内存，重启后需重新填写；勾选「记住」可免重填。")}
                </div>
              </div>
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={() => setShowLlm(false)}>{t("取消")}</button>
              <button className="btn btn-primary" onClick={async () => {
                try {
                  await api.setConfig({
                    llm_base_url: cfg.llm_base_url, llm_model: cfg.llm_model,
                    llm_api_key: (cfg as any).llm_api_key, use_llm: cfg.use_llm,
                    use_subject_detection: cfg.use_subject_detection,
                    use_rembg: cfg.use_rembg,
                    use_pyiqa: cfg.use_pyiqa,
                    pyiqa_metric: cfg.pyiqa_metric,
                    remember_key: rememberKey,
                  })
                  notify(rememberKey ? t("已保存，Key 将在本机保留") : t("已保存"))
                  setShowLlm(false)
                } catch (e) { notify(String(e), 'error') }
              }}>{t("保存")}</button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 评分模式弹窗 ============ */}
      {showScoring && cfg && (
        <div className="modal-backdrop" onClick={() => setShowScoring(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">{t("评分模式")}</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowScoring(false)} aria-label={t("关闭")}><Icon name="close" size={15} /></button>
            </div>
            <div className="modal-body">
              <div style={{ marginBottom: 22 }}>
                <label className="field-label">{t("评分基准")}</label>
                <div className="score-mode-list">
                  <label className={`score-mode-item ${(cfg.score_mode ?? 'absolute') === 'absolute' ? 'is-on' : ''}`}>
                    <input type="radio" name="score-mode"
                      checked={(cfg.score_mode ?? 'absolute') === 'absolute'}
                      onChange={() => setCfg((c) => c ? { ...c, score_mode: 'absolute' } : c)} />
                    <span className="score-mode-text">
                      <b>{t("绝对分（推荐）")}</b>
                      <small>{t("分数只由照片本身决定，新增照片或重新扫描都不会改变已有分数")}</small>
                    </span>
                  </label>
                  <label className={`score-mode-item ${cfg.score_mode === 'percentile' ? 'is-on' : ''}`}>
                    <input type="radio" name="score-mode"
                      checked={cfg.score_mode === 'percentile'}
                      onChange={() => setCfg((c) => c ? { ...c, score_mode: 'percentile' } : c)} />
                    <span className="score-mode-text">
                      <b>{t("批次相对分")}</b>
                      <small>{t("按本批照片的相对排名打分，适合「挑最好的」；批次成员变化会让所有分数重排")}</small>
                    </span>
                  </label>
                </div>
              </div>

              <div style={{ marginBottom: 22 }}>
                <label className="field-label">{t("AI 评分权重")}</label>
                <div className="weight-slider-row">
                  <input type="range" min={0} max={100} step={5}
                    value={Math.round((cfg.llm_score_weight ?? 0.5) * 100)}
                    onChange={(e) => setCfg((c) => c ? {
                      ...c, llm_score_weight: Number(e.target.value) / 100,
                    } : c)} />
                  <span className="weight-slider-val">
                    {t('本地')} {Math.round((1 - (cfg.llm_score_weight ?? 0.5)) * 100)}% · AI {Math.round((cfg.llm_score_weight ?? 0.5) * 100)}%
                  </span>
                </div>
                <div className="insp-sub" style={{ marginTop: 6 }}>{t("AI 点评后四维分数与总分按此权重融合；50/50 即取平均。\n                  调整后对已点评照片重新点评即可按新权重更新。")}</div>
              </div>

              <div style={{ marginBottom: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <label className="field-label" style={{ margin: 0 }}>{t("本地画质模型权重")}</label>
                  <button className="btn btn-sm btn-quiet" onClick={() => setCfg((c) => c ? { ...c, model_weights: {} } : c)}>{t("恢复等权")}</button>
                </div>
                <div className="insp-sub" style={{ margin: '6px 0 10px' }}>{t("默认等权取平均。数值越大影响越大，只有已下载的模型参与评分；\n                  设置权重后所有模型统一加权融合，需点「重新评分」刷新历史分数。")}</div>
                {(() => {
                  const models = (localModels?.models || []).filter((m) => m.installed)
                  if (!models.length) return <div className="insp-sub">{t("暂无已下载的本地画质模型，可在「大模型设置」中下载。")}</div>
                  const weights = cfg.model_weights ?? {}
                  const vals = models.map((m) => weights[m.metric] ?? 5)
                  const sum = vals.reduce((a, b) => a + b, 0)
                  return models.map((m, i) => (
                    <div key={m.id} className="model-weight-row">
                      <span className="model-weight-name">{m.name}</span>
                      <input type="range" min={1} max={10} step={1}
                        value={weights[m.metric] ?? 5}
                        onChange={(e) => setCfg((c) => c ? {
                          ...c,
                          model_weights: { ...(c.model_weights || {}), [m.metric]: Number(e.target.value) },
                        } : c)} />
                      <span className="model-weight-val">{Math.round(vals[i] / sum * 100)}%</span>
                    </div>
                  ))
                })()}
              </div>
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={() => setShowScoring(false)}>{t("取消")}</button>
              <button className="btn btn-primary" onClick={async () => {
                try {
                  const weights: Record<string, number> = {}
                  for (const m of (localModels?.models || []).filter((x) => x.installed)) {
                    weights[m.metric] = cfg.model_weights?.[m.metric] ?? 5
                  }
                  await api.setConfig({
                    score_mode: cfg.score_mode ?? 'absolute',
                    llm_score_weight: cfg.llm_score_weight,
                    model_weights: weights,
                    remember_config: true,
                  })
                  notify(t("评分模式已保存"))
                  setShowScoring(false)
                  api.getStatus().then(setStatus).catch(() => {})
                } catch (e) { notify(String(e), 'error') }
              }}>{t("保存")}</button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 设计规范弹窗 ============ */}
      {showSpec && (
        <div className="modal-backdrop" onClick={() => setShowSpec(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">{t("设计规范速查")}</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowSpec(false)} aria-label={t("关闭")}><Icon name="close" size={15} /></button>
            </div>
            <div className="modal-body">
              <div style={{ display: 'grid', gap: 20 }}>
                <div>
                  <div className="insp-label">{t("色彩")}</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>{t("OKLCH 暖调中性灰（chroma 0.005–0.012，色相 60–70）+ 墨黑 + 单一朱红强调。\n                    强调色视觉权重约 10%，只用于入选状态、当前步骤、主操作与焦点环。")}</p>
                </div>
                <div>
                  <div className="insp-label">{t("字体")}</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>{t("三族分工：展示衬线（Iowan Old Style / Songti SC）· UI 系统无衬线（Segoe UI Variable / PingFang SC）\n                    · 数值 DIN（Bahnschrift）。分数启用 tabular-nums 对齐。")}</p>
                </div>
                <div>
                  <div className="insp-label">{t("空间")}</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>{t("4pt 基准（4/8/12/16/24/32/48），开放网格 + 1px 细线分区，不用卡片套卡片。\n                    照片网格用自适应列数。")}</p>
                </div>
                <div>
                  <div className="insp-label">{t("无障碍")}</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>{t("WCAG AA 对比度、完整键盘可达、状态由形状 + 文字而非仅颜色表达、\n                    2px 焦点环、遵循 prefers-reduced-motion。")}</p>
                </div>
              </div>
            </div>
            <div className="modal-foot">
              <button className="btn btn-primary" onClick={() => setShowSpec(false)}>{t("知道了")}</button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 右键菜单 ============ */}
      {ctxMenu && (
        <>
          <div className="ctx-backdrop" onClick={() => setCtxMenu(null)} onContextMenu={(e) => { e.preventDefault(); setCtxMenu(null) }} />
          <div className="ctx-menu" style={{ left: ctxMenu.x, top: ctxMenu.y }}>
            <div className="ctx-title">{ctxMenu.photo.name}</div>
            {ctxMenu.photo.group_id && ctxMenu.photo.group_size > 1 && (
              <button onClick={() => { expandStack(ctxMenu.photo.group_id!); setCtxMenu(null) }}>
                {t('展开相似组')}（{ctxMenu.photo.group_size} {t('张')}） <span>{t("选择导出哪一张")}</span>
              </button>
            )}
            <button onClick={() => openInfo(ctxMenu.photo)}>{t("图片详细信息")}<span>{t("拍摄参数 · 文件大小")}</span>
            </button>
            <button onClick={() => { setLightboxId(ctxMenu.photo.id); resetView(); setCtxMenu(null) }}>{t("全屏预览原图")}<span>{t("ESC 退出 · ←→ 切换")}</span>
            </button>
            <button onClick={() => {
              const id = ctxMenu.photo.id
              setCtxMenu(null)
              api.revealFile(id).catch((e) => notify(String(e), 'error'))
            }}>{t("打开文件所在位置")}<span>{t("在资源管理器中选中")}</span>
            </button>
            <div className="ctx-sep" />
            <button onClick={() => { toggleSelect(ctxMenu.photo.id); setCtxMenu(null) }}>
              {selected.has(ctxMenu.photo.id) ? t("取消勾选") : t("加入勾选")}
            </button>
            <button onClick={() => { toggleExclude(ctxMenu.photo.id); setCtxMenu(null) }}>
              {excluded.has(ctxMenu.photo.id) ? t("恢复图片") : t("排除图片")}
            </button>
          </div>
        </>
      )}

      {/* ============ 图片详细信息 ============ */}
      {showInfo && detail && (
        <div className="modal-backdrop" onClick={() => setShowInfo(false)}>
          <div className="modal info-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <h3 className="modal-title">{t("图片详细信息")}</h3>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowInfo(false)} aria-label={t("关闭")}><Icon name="close" size={15} /></button>
            </div>
            <div className="info-body">
              <div className="info-preview">
                <img src={`/api/preview/${detail.id}`} alt={detail.rel_path} />
              </div>
              <div className="info-fields">
                <div className="info-group-title">{t("文件")}</div>
                <div className="info-grid">
                  <div className="info-k">{t("文件名")}</div><div className="info-v">{detail.rel_path.split(/[\\/]/).pop()}</div>
                  <div className="info-k">{t("完整路径")}</div><div className="info-v info-path" title={detail.path}>{detail.path}</div>
                  <div className="info-k">{t("文件大小")}</div><div className="info-v">{formatSize(Number(detail.exif.file_size) || null)}</div>
                  <div className="info-k">{t("像素尺寸")}</div><div className="info-v">{detail.width} × {detail.height}</div>
                  <div className="info-k">{t("格式")}</div><div className="info-v">{detail.format?.toUpperCase() || '—'}</div>
                </div>
                <div className="info-group-title">{t("拍摄参数")}</div>
                <div className="info-grid">
                  {([
                    [t("拍摄时间"), detail.exif.taken_at],
                    [t("相机"), detail.exif.camera],
                    [t("镜头"), detail.exif.lens],
                    [t("焦距"), detail.exif.focal_length != null ? `${detail.exif.focal_length} mm` : null],
                    [t("等效焦距"), detail.exif.focal_length_35mm != null ? `${detail.exif.focal_length_35mm} mm` : null],
                    [t("光圈"), detail.exif.aperture != null ? `f/${detail.exif.aperture}` : null],
                    [t("快门"), detail.exif.shutter],
                    ['ISO', detail.exif.iso],
                    [t("曝光补偿"), detail.exif.exposure_bias != null ? `${Number(detail.exif.exposure_bias) > 0 ? '+' : ''}${detail.exif.exposure_bias} EV` : null],
                    [t("曝光模式"), detail.exif.exposure_program],
                    [t("测光模式"), detail.exif.metering_mode],
                    [t("白平衡"), detail.exif.white_balance],
                    [t("闪光灯"), detail.exif.flash],
                    [t("色彩空间"), detail.exif.color_space],
                    [t("机身序列号"), detail.exif.body_serial],
                    [t("快门次数"), detail.exif.shutter_count != null ? t("{0} 次", detail.exif.shutter_count) : t("未记录（相机未写入）")],
                  ] as [string, string | number | null | undefined][]).map(([k, v]) => (
                    <div key={k} className="info-pair">
                      <div className="info-k">{k}</div>
                      <div className="info-v">{v == null || v === '' ? '—' : String(v)}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
            <div className="modal-foot">
              <button onClick={() => { setShowInfo(false); setLightboxId(detail.id); resetView() }}>{t("全屏预览")}</button>
              <button className="btn btn-primary" onClick={() => setShowInfo(false)}>{t("关闭")}</button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 全屏原图预览 ============ */}
      {lightboxId != null && (() => {
        const lbPhoto = photos[lightboxIndex]
        const lbStar = scoreToStar(lbPhoto?.total)
        return (
        <div className="lightbox" onClick={() => setLightboxId(null)}>
          <div className="lightbox-bar" onClick={(e) => e.stopPropagation()}>
            <span className="lightbox-title">
              {lbPhoto?.name || `#${lightboxId}`}
              <span className="lightbox-count">{lightboxIndex + 1} / {photos.length}</span>
            </span>
            {/* 可点击星级覆写 + 收藏 + 删除，直接放在顶部，与照片主体分离不遮挡 */}
            <div className="lightbox-edit-tools">
              <span className="lb-star-group" title={t("点击星级覆写分数")}>
                {[1, 2, 3, 4, 5].map((n) => (
                  <button
                    key={n}
                    className={`lb-star-btn${n <= lbStar ? ' is-on' : ''}`}
                    disabled={!lbPhoto}
                    onClick={() => lbPhoto && setLightboxStar(lbPhoto, n)}
                    title={t("覆写为 {0} 星（{1} 分）", n, starToScore(n))}
                  >★</button>
                ))}
              </span>
              {lbPhoto?.total != null && (
                <span className="lightbox-score-num" title={t("当前分数")}>{Math.round(lbPhoto.total)}</span>
              )}
              <span className="lb-tool-sep" />
              <button
                className={`lb-tool${lbPhoto?.favorite ? ' is-fav' : ''}`}
                disabled={!lbPhoto}
                onClick={() => lbPhoto && toggleFavorite(lbPhoto)}
                title={lbPhoto?.favorite ? t("取消收藏") : t("收藏这张")}
              ><Icon name={lbPhoto?.favorite ? 'heartFill' : 'heart'} size={14} /> {lbPhoto?.favorite ? t("已收藏") : t("收藏")}</button>
              <button
                className="lb-tool lb-delete"
                disabled={!lbPhoto}
                onClick={() => lbPhoto && deleteOne(lbPhoto)}
                title={t("永久删除这张照片（不进回收站）")}
              >{t("删除")}</button>
            </div>
            <div className="lightbox-actions">
              <button onClick={() => zoomAt(1 / 1.2)} title={t("缩小")} aria-label={t("缩小")}><Icon name="zoomOut" size={16} /></button>
              <span className="lightbox-zoom">{Math.round(lightboxZoom * 100)}%</span>
              <button onClick={() => zoomAt(1.2)} title={t("放大")} aria-label={t("放大")}><Icon name="zoomIn" size={16} /></button>
              {lightboxZoom !== 1 && <button onClick={resetView} title={t("还原 (0)")} aria-label={t("还原")}><Icon name="reset" size={16} /></button>}
              <button onClick={() => setLightboxId(null)} title={t("关闭 ESC")} aria-label={t("关闭")}><Icon name="close" size={16} /></button>
            </div>
          </div>
          <div
            className="lightbox-stage"
            onClick={(e) => e.stopPropagation()}
            onWheel={(e) => { e.preventDefault(); zoomAt(e.deltaY < 0 ? 1.12 : 1 / 1.12, e.clientX, e.clientY) }}
            onMouseDown={(e) => {
              if (e.button !== 0 || lightboxZoom <= 1) return
              dragRef.current = { x: e.clientX, y: e.clientY, panX: lightboxPan.x, panY: lightboxPan.y }
            }}
            onMouseMove={(e) => {
              const d = dragRef.current
              if (!d) return
              setLightboxPan({ x: d.panX + (e.clientX - d.x), y: d.panY + (e.clientY - d.y) })
            }}
            onMouseUp={() => { dragRef.current = null }}
            onMouseLeave={() => { dragRef.current = null }}
          >
            <button className="lightbox-nav prev" onClick={() => stepLightbox(-1)} disabled={photos.length < 2} title={t("上一张 ←")} aria-label={t("上一张")}><Icon name="chevronLeft" size={26} /></button>
            <img
              src={`/api/preview/${lightboxId}`}
              alt={t("原图预览")}
              className={lightboxZoom > 1 ? 'zoomed' : ''}
              style={{ transform: `translate(${lightboxPan.x}px, ${lightboxPan.y}px) scale(${lightboxZoom})` }}
              onDoubleClick={(e) => { e.stopPropagation(); resetView() }}
              draggable={false}
            />
            <button className="lightbox-nav next" onClick={() => stepLightbox(1)} disabled={photos.length < 2} title={t("下一张 →")} aria-label={t("下一张")}><Icon name="chevronRight" size={26} /></button>
          </div>
          <div className="lightbox-hint" onClick={(e) => e.stopPropagation()}>{t("滚轮缩放 · 放大后拖动 · 双击还原 · ESC 关闭 · ← → 切换")}</div>
        </div>
        )
      })()}

      {toast && <div className="toast" data-kind={toast.kind}>{toast.text}</div>}
    </div>
  )
}

/** 字节数格式化。 */
function formatSize(n: number | null | undefined): string {
  if (n == null) return '—'
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / 1024 / 1024).toFixed(2)} MB`
}

/** 触发系统文件夹选择对话框（桌面端走 pywebview 桥，浏览器模式走后端接口）。 */
async function pickFolder(): Promise<string | null> {
  const pywebview = (window as any).pywebview
  if (pywebview?.api?.select_folder) {
    try {
      return await pywebview.api.select_folder()
    } catch {
      // 桌面桥失败时再试后端接口
    }
  }
  try {
    const r = await api.pickFolder()
    return r.path
  } catch {
    return null
  }
}
