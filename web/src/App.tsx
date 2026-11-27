import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  api, AppConfig, ExportPlanResponse, JobState, PhotoBrief, PhotoDetail, StatusResponse,
} from './lib/api'
import './styles.css'

const STEPS = [
  { no: '01', key: 'setup', title: '源与目标', desc: '选择路径与输出方式' },
  { no: '02', key: 'scan', title: '扫描分类', desc: '递归扫描与题材识别' },
  { no: '03', key: 'score', title: '本地评分', desc: '四维打分与连拍去重' },
  { no: '04', key: 'export', title: '筛选导出', desc: '阈值筛选与安全落盘' },
] as const

type StepKey = typeof STEPS[number]['key']

const DIM_KEYS = ['technical', 'perceptual', 'composition', 'aesthetic'] as const

const STAGE_LABELS: Record<string, string> = {
  scan: '扫描文件', analyze: '本地评分', fuse: '融合去重',
  llm: '大模型点评', export: '导出', done: '完成', error: '出错',
}

/** 源目录未显式指定目标时，默认输出到源目录下的 like/。 */
function likeDirOf(source?: string | null): string {
  if (!source) return ''
  return `${source.replace(/[\\/]+$/, '')}\\like`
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
  { value: 'raw', label: '全部 RAW' },
  { value: 'nef', label: 'NEF · 尼康' },
  { value: 'nrw', label: 'NRW · 尼康' },
  { value: 'cr3', label: 'CR3 · 佳能' },
  { value: 'cr2', label: 'CR2 · 佳能' },
  { value: 'crw', label: 'CRW · 佳能' },
  { value: 'arw', label: 'ARW · 索尼' },
  { value: 'sr2', label: 'SR2 · 索尼' },
  { value: 'raf', label: 'RAF · 富士' },
  { value: 'orf', label: 'ORF · 奥林巴斯' },
  { value: 'rw2', label: 'RW2 · 松下' },
  { value: 'rwl', label: 'RWL · 徕卡' },
  { value: 'pef', label: 'PEF · 宾得' },
  { value: 'ptx', label: 'PTX · 宾得' },
  { value: 'dng', label: 'DNG · 通用' },
  { value: 'x3f', label: 'X3F · 适马' },
  { value: 'srw', label: 'SRW · 三星' },
  { value: '3fr', label: '3FR · 哈苏' },
  { value: 'iiq', label: 'IIQ · 飞思' },
]

export default function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>('light')
  const [step, setStep] = useState<StepKey>('setup')
  const [cfg, setCfg] = useState<AppConfig | null>(null)
  const [status, setStatus] = useState<StatusResponse | null>(null)
  const [photos, setPhotos] = useState<PhotoBrief[]>([])
  const [photoTotal, setPhotoTotal] = useState(0)
  const [catCounts, setCatCounts] = useState<Record<string, number>>({})
  const [detail, setDetail] = useState<PhotoDetail | null>(null)
  // 视图：默认「历史评分」（全库已评分），扫描后切到 source，可切到收藏
  const [view, setView] = useState<'source' | 'history' | 'favorite'>('history')
  const [histStats, setHistStats] = useState<{ scored: number; favorite: number }>({ scored: 0, favorite: 0 })
  const [page, setPage] = useState(0)
  const PAGE_SIZE = 60
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [activeId, setActiveId] = useState<number | null>(null)
  const [exportMode, setExportMode] = useState<'threshold' | 'selected'>('threshold')
  const [excluded, setExcluded] = useState<Set<number>>(new Set())
  const [filterCat, setFilterCat] = useState<string>('')
  const [minScore, setMinScore] = useState(0)
  // 排序：字段 + 方向（asc/desc）
  const [sortBy, setSortBy] = useState<'total' | 'name' | 'size' | 'taken'>('total')
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc')
  // 拍摄日期区间（YYYY-MM-DD）与图片格式筛选
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')
  const [formatFilter, setFormatFilter] = useState<string>('')
  const [showFormatMenu, setShowFormatMenu] = useState(false)
  // 导出附带文件（用户勾选）：XMP sidecar 与 report.csv/json
  const [writeSidecar, setWriteSidecar] = useState(true)
  const [writeReports, setWriteReports] = useState(true)
  // RAW 底片目录：按文件名匹配导出
  const [rawSourceDir, setRawSourceDir] = useState('')
  // 相似组堆叠展开时的成员数据（group_id -> 成员列表）
  const [stackMembers, setStackMembers] = useState<Record<string, PhotoBrief[]>>({})
  const [expandedStack, setExpandedStack] = useState<string | null>(null)
  const [threshold, setThreshold] = useState(70)
  const [job, setJob] = useState<JobState>({ running: false, stage: '', done: 0, total: 0, detail: '' })
  const [toast, setToast] = useState<{ text: string; kind?: 'ok' | 'error' } | null>(null)
  const [showExport, setShowExport] = useState(false)
  const [showLlm, setShowLlm] = useState(false)
  const [rememberKey, setRememberKey] = useState(false)
  // 单张 AI 点评的独立进度（与全局 job 分开：单张点评 total=1，进度条没意义，
  // 这里用「阶段文案 + 耗时计时」来表达"正在做什么"）
  const [reviewing, setReviewing] = useState<{ photoId: number; startedAt: number } | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const [showSpec, setShowSpec] = useState(false)
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; photo: PhotoBrief } | null>(null)
  const [showInfo, setShowInfo] = useState(false)
  const [lightboxId, setLightboxId] = useState<number | null>(null)
  const [lightboxZoom, setLightboxZoom] = useState(1)
  const [lightboxPan, setLightboxPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 })
  const dragRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null)
  const [plan, setPlan] = useState<ExportPlanResponse | null>(null)
  const [scoreOverride, setScoreOverride] = useState('')
  const [busy, setBusy] = useState(false)
  const toastTimer = useRef<number | null>(null)
  const wasRunning = useRef(false)
  // 目标目录：优先用户显式设置 → 源目录下的 like/ → 空（未选源目录时）
  const effectiveTarget = cfg?.target_dir || likeDirOf(cfg?.source_dir) || cfg?.default_target_dir || ''
  /** 导出范围说明：跟随当前视图，避免用户误以为导的是当前源目录。 */
  const scopeLabel = view === 'favorite' ? '收藏' : view === 'history' ? '历史评分' : '本次扫描结果'

  const notify = useCallback((text: string, kind: 'ok' | 'error' = 'ok') => {
    setToast({ text, kind })
    if (toastTimer.current) window.clearTimeout(toastTimer.current)
    toastTimer.current = window.setTimeout(() => setToast(null), 4200)
  }, [])

  // 主题
  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  // 初始加载配置
  useEffect(() => {
    api.getConfig().then((c) => {
      setCfg(c)
      setRememberKey(!!c.remember_key)
    }).catch((e) => notify(String(e), 'error'))
  }, [notify])

  // 进度轮询
  useEffect(() => {
    const t = window.setInterval(() => {
      api.getProgress().then(setJob).catch(() => {})
    }, 900)
    return () => window.clearInterval(t)
  }, [])

  // 拉取照片列表：历史/收藏视图跨目录分页，source 视图只看当前源目录。
  // 始终从第 0 页重新加载；「加载更多」单独走 loadMore 追加，避免重复渲染整页。
  const listParams = useCallback((offset: number) => ({
    limit: PAGE_SIZE, offset, scope: view === 'source' ? 'source' : view,
    sort: sortBy, order: sortDir,
    category: filterCat || undefined,
    min_score: minScore > 0 ? minScore : undefined,
    date_from: dateFrom || undefined,
    date_to: dateTo || undefined,
    formats: formatFilter || undefined,
  }), [view, sortBy, sortDir, filterCat, minScore, dateFrom, dateTo, formatFilter])

  const refreshPhotos = useCallback(async () => {
    try {
      setPage(0)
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
    } catch (e) {
      notify(String(e), 'error')
    }
  }, [listParams, page, notify])

  useEffect(() => { refreshPhotos() }, [refreshPhotos])

  // 任务进行中刷新照片列表；完成后刷新状态并提示结果
  useEffect(() => {
    if (job.running && (job.stage === 'scan' || job.stage === 'analyze')) {
      refreshPhotos()
    }
    if (wasRunning.current && !job.running) {
      refreshPhotos()
      api.getStatus().then(setStatus).catch(() => {})
      if (job.stage === 'error') notify(`处理失败：${job.detail}`, 'error')
      else if (job.stage === 'done') notify('扫描与评分完成')
    }
    wasRunning.current = job.running
  }, [job.running, job.stage, job.done, job.detail, refreshPhotos, notify])

  // 详情面板跟随「最后勾选的一张」；取消勾选后回退到上一个勾选的
  useEffect(() => {
    if (activeId == null) { setDetail(null); return }
    let alive = true
    api.getPhoto(activeId).then((d) => {
      if (alive) {
        setDetail(d)
        setScoreOverride(d.total != null ? String(Math.round(d.total)) : '')
      }
    }).catch(() => { if (alive) setDetail(null) })
    return () => { alive = false }
  }, [activeId])

  // 点评计时：让「已等待 N 秒」实时跳动，用户能看到程序还活着
  useEffect(() => {
    if (!reviewing) { setElapsed(0); return }
    const t = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - reviewing.startedAt) / 1000))
    }, 500)
    return () => window.clearInterval(t)
  }, [reviewing])

  // 手动覆写后刷新
  const reloadDetail = useCallback(async () => {
    if (activeId == null) return
    const d = await api.getPhoto(activeId)
    setDetail(d)
    setScoreOverride(d.total != null ? String(Math.round(d.total)) : '')
    refreshPhotos()
  }, [activeId, refreshPhotos])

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
      if (r.favorite !== next) throw new Error('收藏状态未生效')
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

  // 堆叠中选择某张作为导出代表：勾选它并取消同组其它成员的勾选
  const chooseStackMember = (groupId: string, member: PhotoBrief) => {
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
    api.getPhoto(member.id).then(setDetail).catch(() => {})
    setExportMode('selected')
    notify(`已选择 ${member.name} 作为该组导出代表`)
  }

  // 右键菜单：查看详细信息（用已有 activeId 详情数据，未选中时先选中）
  const openInfo = (photo: PhotoBrief) => {
    setCtxMenu(null)
    setActiveId(photo.id)
    api.getPhoto(photo.id).then(setDetail).catch((e) => notify(String(e), 'error'))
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
      const next = Math.max(0.25, Math.min(8, z * factor))
      // 以鼠标位置为中心缩放：调整 pan 使光标下的图像点保持不动
      if (clientX != null && clientY != null && z > 0) {
        const rect = (document.querySelector('.lightbox-stage') as HTMLElement | null)?.getBoundingClientRect()
        if (rect) {
          const cx = clientX - rect.left - rect.width / 2
          const cy = clientY - rect.top - rect.height / 2
          setLightboxPan((p) => ({
            x: cx - (cx - p.x) * (next / z),
            y: cy - (cy - p.y) * (next / z),
          }))
        }
      } else if (next === 1) {
        setLightboxPan({ x: 0, y: 0 })
      }
      return next
    })
  }

  useEffect(() => {
    if (lightboxId == null && !showInfo && !ctxMenu) return
    const onKey = (e: KeyboardEvent) => {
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
  }, [lightboxId, showInfo, ctxMenu, photos, resetView])

  const startScan = async () => {
    try {
      setBusy(true)
      // 点击扫描 = 清空页面：清掉上一轮勾选/详情/排除状态，切到 source 视图
      // 否则换目录后 selected 里残留旧照片 id，导出数量会显示错。
      setSelected(new Set())
      setExcluded(new Set())
      setActiveId(null)
      setDetail(null)
      setView('source')
      setFilterCat('')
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
      })
      await api.scan({ source_dir: cfg?.source_dir })
      setStep('score')
      notify('扫描已启动')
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
      await api.review({ photo_ids: [photoId], detail: 'low' })
      setReviewing({ photoId, startedAt: Date.now() })
      notify('AI 点评已提交，正在等待模型返回…')
      const poll = window.setInterval(async () => {
        try {
          const j = await api.getProgress()
          setJob(j)   // 关键：同步全局进度，界面上的阶段指示器才会动
          if (!j.running) {
            window.clearInterval(poll)
            setReviewing(null)
            reloadDetail()
            api.getStatus().then(setStatus).catch(() => {})
            if (j.stage === 'error') {
              notify(`AI 点评失败：${j.detail}`, 'error')
            } else {
              try {
                const d = JSON.parse(j.detail || '{}')
                notify(d.total
                  ? `AI 点评完成（${d.ok}/${d.total} 成功）`
                  : 'AI 点评完成')
              } catch { notify('AI 点评完成') }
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

  const openExport = async () => {
    try {
      const p = await api.exportPlan({
        target_dir: cfg?.target_dir || undefined,
        mode: cfg?.copy_mode,
        min_score: exportMode === 'threshold' ? threshold : undefined,
        selected_ids: exportMode === 'selected' ? Array.from(selected) : undefined,
        // 按勾选导出时尊重用户逐张选择，不再做连拍组自动去重
        keep_only_best_in_group: exportMode === 'threshold',
        // 导出范围跟随当前视图：历史/收藏视图导出的就是那一批
        scope: view === 'source' ? 'source' : view,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        formats: formatFilter || undefined,
        raw_source_dir: rawSourceDir || undefined,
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
      const r = await api.exportRun({
        target_dir: plan.target_dir!,
        mode: plan.mode,
        min_score: exportMode === 'threshold' ? threshold : undefined,
        selected_ids: exportMode === 'selected' ? Array.from(selected) : undefined,
        keep_only_best_in_group: exportMode === 'threshold',
        scope: view === 'source' ? 'source' : view,
        date_from: dateFrom || undefined,
        date_to: dateTo || undefined,
        formats: formatFilter || undefined,
        raw_source_dir: rawSourceDir || undefined,
        write_sidecar: writeSidecar,
        write_reports: writeReports,
      })
      notify(`导出完成：${r.copied + r.moved} 张照片${r.raw_copied ? ` + ${r.raw_copied} 张底片` : ''}${r.failed ? `，${r.failed} 失败` : ''}`)
      setShowExport(false)
    } catch (e) {
      notify(String(e), 'error')
    } finally {
      setBusy(false)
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
          <span className="brand-sub">影像筛选工作台</span>
        </div>
        <div className="appbar-div" />
        <div className="batch">
          {status?.source_root ? (
            <>批次 <b>{status.source_root.split(/[\\/]/).slice(-1)[0]}</b> · {status.db.photos} 张</>
          ) : (
            '未选择源目录'
          )}
        </div>
        <div className="appbar-actions">
          <button className="icon-btn" onClick={() => setShowSpec(true)} title="设计规范">规范</button>
          <button
            className="icon-btn"
            aria-pressed={theme === 'dark'}
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
            title="切换主题"
          >
            {theme === 'light' ? '暗' : '亮'}
          </button>
        </div>
      </header>

      <div className="workspace">
        {/* ============ rail ============ */}
        <nav className="rail">
          <div className="rail-title">工作流</div>
          {STEPS.map((s) => (
            <button
              key={s.key}
              className="step"
              aria-current={step === s.key ? 'step' : undefined}
              onClick={() => setStep(s.key)}
            >
              <span className="step-no">{s.no}</span>
              <span className="step-title">{s.title}</span>
              <span className="step-desc">{s.desc}</span>
            </button>
          ))}
          <div className="rail-note">
            <strong>运行状态</strong><br />
            模型层 {status?.model_status.available ? '已启用' : '未启用'}<br />
            分类器 {status?.classifier_status.clip_available ? 'CLIP' : '启发式'}<br />
            已点评 {status?.db.llm_reviews ?? 0} 张
          </div>
        </nav>

        {/* ============ stage ============ */}
        <main className="stage">
          {/* --- 01 源与目标 --- */}
          <section className="section" id="setup">
            <div className="sec-head">
              <span className="sec-kicker">01</span>
              <h2 className="sec-title">源与目标</h2>
              <span className="sec-note">默认输出到源目录下的 like/</span>
            </div>
            <p className="hint">
              选择待筛选的照片目录。默认输出到源目录下的 <code>like/</code>；
              目标目录与复制/移动方式在第 04 步「筛选导出」中设置。
            </p>
            <div className="setup-grid">
              <div>
                <label className="field-label" htmlFor="src">源目录</label>
                <div className="path-row">
                  <input
                    id="src" className="path-input" value={cfg?.source_dir || ''}
                    placeholder="D:\Photos\2026"
                    onChange={(e) => setCfg((c) => c ? { ...c, source_dir: e.target.value } : c)}
                  />
                  <button className="btn btn-sm" onClick={async () => {
                    const p = await pickFolder()
                    if (p) setCfg((c) => c ? { ...c, source_dir: p } : c)
                    else notify('未能打开目录选择窗口', 'error')
                  }}>浏览</button>
                </div>
              </div>
              <div>
                <span className="field-label">大模型</span>
                <label className="switch-wrap">
                  <span className="switch">
                    <input
                      type="checkbox" checked={!!cfg?.use_llm}
                      onChange={(e) => setCfg((c) => c ? { ...c, use_llm: e.target.checked } : c)}
                    />
                    <span />
                  </span>
                  使用大模型做语义点评
                  {cfg?.llm_has_key ? '（已配置 Key）' : '（未配置 Key）'}
                </label>
              </div>
            </div>

            <div className="control-row" style={{ marginTop: 24 }}>
              <button className="btn btn-primary" onClick={startScan} disabled={busy || !cfg?.source_dir}>
                开始扫描
              </button>
              <button className="btn" onClick={() => setShowLlm(true)}>大模型设置</button>
              <button className="btn btn-quiet" onClick={async () => {
                try {
                  const h = await api.llmHealth()
                  notify(h.ok ? `端点可用：${h.models?.slice(0, 3).join(', ')}` : `端点异常：${h.error}`, h.ok ? 'ok' : 'error')
                } catch (e) { notify(String(e), 'error') }
              }}>检测端点</button>
            </div>
          </section>

          {/* --- 02/03 评分与筛选 --- */}
          <section className="section" id="score">
            <div className="sec-head">
              <span className="sec-kicker">02 · 03</span>
              <h2 className="sec-title">扫描 · 评分 · 筛选</h2>
              <span className="sec-note">{photoTotal} 张{view === 'source' ? '（当前目录）' : view === 'favorite' ? '收藏' : '历史评分'}</span>
            </div>

            {/* 视图切换：历史评分（默认）/ 收藏 / 当前扫描结果 */}
            <div className="control-row view-switch" style={{ margin: '4px 0 12px' }}>
              <button
                className="chip" aria-pressed={view === 'history'}
                onClick={() => setView('history')}
              >历史评分 <span className="chip-count">{histStats.scored}</span></button>
              <button
                className="chip" aria-pressed={view === 'favorite'}
                onClick={() => setView('favorite')}
              >♥ 收藏 <span className="chip-count">{histStats.favorite}</span></button>
              <button
                className="chip" aria-pressed={view === 'source'}
                onClick={() => setView('source')}
              >当前扫描</button>
              <span className="view-hint">启动默认显示历史评分，点击「开始扫描」切换到本次结果</span>
            </div>

            {job.running && (
              <div className="progress-line">
                <div className="progress"><i style={{ width: `${progressPct}%` }} /></div>
                <span className="progress-txt">
                  {STAGE_LABELS[job.stage] || job.stage} {job.done}/{job.total} {progressPct}%
                  {job.detail ? ` · ${job.detail}` : ''}
                </span>
                <button className="btn btn-sm" onClick={() => api.stop()}>中止</button>
              </div>
            )}

            {!job.running && job.stage === 'done' && lastResult && (
              <div className="done-strip">
                完成：扫描 {lastResult.scanned ?? 0} 张 · 评分 {lastResult.scored ?? 0} 张 ·
                分类 {lastResult.classified ?? 0} 张 · 相似组 {lastResult.groups ?? 0} ·
                用时 {Number(lastResult.elapsed || 0).toFixed(1)}s
              </div>
            )}
            {!job.running && job.stage === 'error' && (
              <div className="error-strip">处理失败：{job.detail}</div>
            )}

            <div className="control-row" style={{ margin: '16px 0' }}>
              <div className="chips">
                <button className="chip" aria-pressed={filterCat === ''} onClick={() => setFilterCat('')}>
                  全部<span className="chip-count">{photoTotal}</span>
                </button>
                {Object.entries(cfg?.categories || {}).map(([k, label]) => (
                  <button
                    key={k} className="chip" aria-pressed={filterCat === k}
                    onClick={() => setFilterCat(filterCat === k ? '' : k)}
                  >
                    {label}<span className="chip-count">{catCounts[k] || 0}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="filter-bar">
              <div className="filter-group">
                <label className="field-label" style={{ margin: 0 }}>最低分</label>
                <input
                  type="range" min={0} max={100} value={minScore}
                  onChange={(e) => setMinScore(Number(e.target.value))}
                  style={{ width: 140 }}
                />
                <span className="progress-txt">{minScore}</span>
                {minScore > 0 && (
                  <button className="btn btn-sm btn-quiet" onClick={() => setMinScore(0)}>清除</button>
                )}
              </div>

              <div className="filter-group">
                <label className="field-label" style={{ margin: 0 }}>拍摄日期</label>
                <input
                  className="path-input date-input" type="date" value={dateFrom}
                  onChange={(e) => setDateFrom(e.target.value)}
                  aria-label="开始日期"
                />
                <span className="date-sep">至</span>
                <input
                  className="path-input date-input" type="date" value={dateTo}
                  onChange={(e) => setDateTo(e.target.value)}
                  aria-label="结束日期"
                />
                {(dateFrom || dateTo) && (
                  <button className="btn btn-sm btn-quiet"
                    onClick={() => { setDateFrom(''); setDateTo('') }}>清除</button>
                )}
              </div>

              <div className="filter-group format-group">
                <label className="field-label" style={{ margin: 0 }}>格式</label>
                <div className="format-menu">
                  <button
                    className="btn btn-sm format-trigger"
                    onClick={() => setShowFormatMenu((v) => !v)}
                  >{formatFilter
                      ? formatFilter.split(',').map((f) => f.toUpperCase()).join(' / ')
                      : '全部格式'}
                    <span className="caret">▾</span></button>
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
                              <span>{f.label}</span>
                            </label>
                          )
                        })}
                        <button className="btn btn-sm btn-quiet format-clear"
                          onClick={() => setFormatFilter('')}>全部格式</button>
                      </div>
                    </>
                  )}
                </div>
              </div>

              <div className="sort-bar">
                <label className="field-label" style={{ margin: 0 }}>排序</label>
                <select
                  className="select" value={sortBy}
                  onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
                >
                  <option value="total">按分数</option>
                  <option value="name">按名称</option>
                  <option value="size">按大小</option>
                  <option value="taken">按拍摄时间</option>
                </select>
                <button
                  className="btn btn-sm btn-quiet sort-dir"
                  title={sortDir === 'desc' ? '当前：降序，点击切换为升序' : '当前：升序，点击切换为降序'}
                  onClick={() => setSortDir(sortDir === 'desc' ? 'asc' : 'desc')}
                >{sortDir === 'desc' ? '↓ 降序' : '↑ 升序'}</button>
                <button
                  className="btn btn-sm btn-quiet"
                  disabled={selected.size === 0} onClick={clearSelection}
                >取消全选{selected.size > 0 ? ` (${selected.size})` : ''}</button>
              </div>
            </div>

            {photos.length === 0 ? (
              <div className="empty">尚无照片。请在第 01 步选择源目录并点击「开始扫描」。</div>
            ) : (
              <div className="photo-grid">
                {displayPhotos.map(({ photo: p, stack }) => {
                  const working = job.running && job.stage === 'analyze' && job.detail === p.name
                  const status = p.total != null
                    ? '已评分'
                    : working ? '评分中…'
                      : job.running && job.stage === 'scan' ? '发现中' : '待评分'
                  const grouped = stack.length > 1
                  const isOpen = grouped && expandedStack === p.group_id
                  return (
                  <article
                    key={p.id}
                    className={`photo${grouped ? ' is-stack' : ''}`}
                    data-selected={selected.has(p.id)}
                    data-excluded={excluded.has(p.id)}
                    onClick={() => toggleSelect(p.id)}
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
                      <button
                        className={`fav-btn${p.favorite ? ' is-fav' : ''}`}
                        title={p.favorite ? '取消收藏' : '收藏'}
                        aria-label={p.favorite ? '取消收藏' : '收藏'}
                        onClick={(e) => { e.stopPropagation(); toggleFavorite(p) }}
                      >{p.favorite ? '♥' : '♡'}</button>
                      <span className="photo-check">{selected.has(p.id) ? '✓' : ''}</span>
                      {grouped && (
                        <button
                          className={`stack-flag${isOpen ? ' is-open' : ''}`}
                          title="展开相似组，选择导出哪一张"
                          onClick={(e) => { e.stopPropagation(); expandStack(p.group_id!) }}
                        >☰ {stack.length} 张相似{isOpen ? ' ▴' : ' ▾'}</button>
                      )}
                      <span className="photo-score">{p.total != null ? Math.round(p.total) : '—'}</span>
                      <span className="photo-status" data-state={working ? 'working' : p.total != null ? 'done' : 'pending'}>
                        {status}
                      </span>
                    </div>
                    <div className="photo-meta">
                      <div className="photo-name" title={p.rel_path}>{p.name}</div>
                      <div className="photo-sub">
                        {p.category && (
                          <span className="badge badge-accent">
                            {cfg?.categories[p.category] || p.category}
                          </span>
                        )}
                        {p.width && <span>{p.width}×{p.height}</span>}
                      </div>
                    </div>
                    {isOpen && (
                      <div className="stack-tray" onClick={(e) => e.stopPropagation()}>
                        <div className="stack-tray-head">
                          相似组 · {stack.length} 张（顶部为最高分）
                          <button className="icon-btn" onClick={() => setExpandedStack(null)}>✕</button>
                        </div>
                        <div className="stack-tray-items">
                          {(stackMembers[p.group_id!] || stack).map((m) => (
                            <button
                              key={m.id}
                              className={`stack-item${selected.has(m.id) ? ' is-picked' : ''}${m.id === p.id ? ' is-top' : ''}`}
                              title={`${m.name} · ${m.total != null ? Math.round(m.total) : '—'} 分${m.id === p.id ? '（当前顶部）' : ''}`}
                              onClick={() => chooseStackMember(p.group_id!, m)}
                              onContextMenu={(e) => {
                                e.preventDefault(); e.stopPropagation()
                                setCtxMenu({ x: e.clientX, y: e.clientY, photo: m })
                              }}
                            >
                              <img src={m.thumb_url} alt={m.name} loading="lazy" />
                              <span>{m.total != null ? Math.round(m.total) : '—'}</span>
                            </button>
                          ))}
                        </div>
                        <div className="stack-tray-foot">点击某张设为该组导出代表</div>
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
                  加载更多（已显示 {photos.length} / {photoTotal}）
                </button>
              </div>
            )}
          </section>

          {/* --- 04 导出 --- */}
          <section className="section" id="export">
            <div className="sec-head">
              <span className="sec-kicker">04</span>
              <h2 className="sec-title">筛选导出</h2>
              <span className="sec-note">先 dry-run 预览，再执行</span>
            </div>

            {/* 导出卡片：输出方式 + 选取范围 + 目标目录 + 预览 */}
            <div className="export-card">
              <div className="export-card-row">
                <div className="export-field">
                  <span className="field-label">输出方式</span>
                  <div className="segment">
                    <button
                      aria-pressed={cfg?.copy_mode === 'copy'}
                      onClick={() => setCfg((c) => c ? { ...c, copy_mode: 'copy' } : c)}
                    >复制</button>
                    <button
                      aria-pressed={cfg?.copy_mode === 'move'}
                      onClick={() => setCfg((c) => c ? { ...c, copy_mode: 'move' } : c)}
                    >移动</button>
                  </div>
                </div>
                <div className="export-field">
                  <span className="field-label">选取范围</span>
                  <div className="export-mode">
                    <button
                      className="chip" aria-pressed={exportMode === 'threshold'}
                      onClick={() => setExportMode('threshold')}
                    >按分数阈值</button>
                    <button
                      className="chip" aria-pressed={exportMode === 'selected'}
                      disabled={selected.size === 0}
                      onClick={() => setExportMode('selected')}
                    >按勾选照片 ({selected.size})</button>
                  </div>
                </div>
              </div>

              {exportMode === 'threshold' ? (
                <div className="export-card-row">
                  <div className="export-field">
                    <span className="field-label">入选阈值</span>
                    <div className="threshold-row">
                      <input
                        type="range" min={0} max={100} value={threshold}
                        onChange={(e) => setThreshold(Number(e.target.value))}
                        style={{ width: 200 }}
                      />
                      <span className="progress-txt">{threshold} 分</span>
                    </div>
                  </div>
                  <div className="export-field">
                    <span className="field-label">目标目录</span>
                    <div className="target-row">
                      <input
                        id="dst-export" className="path-input" value={effectiveTarget}
                        onChange={(e) => setCfg((c) => c ? { ...c, target_dir: e.target.value } : c)}
                      />
                      <button className="btn btn-sm" onClick={async () => {
                        const p = await pickFolder()
                        if (p) setCfg((c) => c ? { ...c, target_dir: p } : c)
                        else notify('未能打开目录选择窗口', 'error')
                      }}>浏览</button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="export-card-row">
                  <div className="export-field">
                    <span className="field-label">目标目录</span>
                    <div className="target-row">
                      <input
                        id="dst-export" className="path-input" value={effectiveTarget}
                        onChange={(e) => setCfg((c) => c ? { ...c, target_dir: e.target.value } : c)}
                      />
                      <button className="btn btn-sm" onClick={async () => {
                        const p = await pickFolder()
                        if (p) setCfg((c) => c ? { ...c, target_dir: p } : c)
                        else notify('未能打开目录选择窗口', 'error')
                      }}>浏览</button>
                    </div>
                  </div>
                </div>
              )}

              {/* RAW 底片：按文件名匹配导出 */}
              <div className="export-card-row">
                <div className="export-field" style={{ flex: 1 }}>
                  <span className="field-label">RAW 底片目录（可选）</span>
                  <div className="target-row">
                    <input
                      className="path-input" value={rawSourceDir}
                      placeholder="D:\NIKON\NEF —— 按主文件名匹配，如 DSC_0001.JPG → DSC_0001.NEF"
                      onChange={(e) => setRawSourceDir(e.target.value)}
                    />
                    <button className="btn btn-sm" onClick={async () => {
                      const p = await pickFolder()
                      if (p) setRawSourceDir(p)
                      else notify('未能打开目录选择窗口', 'error')
                    }}>浏览</button>
                    {rawSourceDir && (
                      <button className="btn btn-sm btn-quiet" onClick={() => setRawSourceDir('')}>清除</button>
                    )}
                  </div>
                  <div className="export-hint">留空不导出底片；底片始终复制（不会移入回收站），也不写 XMP。</div>
                </div>
              </div>

              {/* 附带文件：XMP sidecar 与 report 由用户勾选 */}
              <div className="export-card-row export-options-row">
                <label className="check-opt">
                  <input type="checkbox" checked={writeSidecar} onChange={(e) => setWriteSidecar(e.target.checked)} />
                  <span>导出 XMP 描述文件 <em>每张照片的评分/点评 sidecar</em></span>
                </label>
                <label className="check-opt">
                  <input type="checkbox" checked={writeReports} onChange={(e) => setWriteReports(e.target.checked)} />
                  <span>导出 report 报告 <em>report.csv / report.json</em></span>
                </label>
              </div>

              {cfg?.copy_mode === 'move' && (
                <div className="warn-strip" style={{ margin: '0 0 14px' }}>
                  <span>⚠</span>
                  <div><b>移动模式不可逆。</b>原图在复制校验通过后被移入 Windows 回收站，
                  可从回收站还原，但清空回收站后无法恢复。建议先用复制模式筛选。</div>
                </div>
              )}

              <div className="export-card-foot">
                <p className="hint" style={{ margin: 0, flex: 1 }}>
                  {exportMode === 'threshold'
                    ? `导出${scopeLabel}中达到 ${threshold} 分的照片；连拍组默认只导出组内最优的一张。`
                    : `只导出已勾选的 ${selected.size} 张（不受分数阈值和连拍组去重限制，人工排除的除外）。`}
                </p>
                <button className="btn btn-primary" onClick={openExport}>
                  预览导出清单
                </button>
              </div>
            </div>
          </section>
        </main>

        {/* ============ inspector ============ */}
        <aside className="inspector">
          {!detail ? (
            <div className="empty">
              选中左侧任意照片<br />查看四维明细、扣分原因与后期建议
            </div>
          ) : (
            <>
              <div className="insp-preview">
                <img src={`/api/preview/${detail.id}`} alt={detail.rel_path} />
              </div>
              <div className="insp-head">
                <div className="insp-title">{detail.rel_path.split(/[\\/]/).pop()}</div>
                <div className="insp-sub">
                  {detail.width}×{detail.height} · {detail.format?.toUpperCase()}
                  {detail.exif.camera ? ` · ${detail.exif.camera}` : ''}
                  {detail.exif.focal_length ? ` · ${detail.exif.focal_length}mm` : ''}
                </div>
                <div className="insp-actions">
                  <button className="btn btn-sm" onClick={() => setShowInfo(true)}>详细信息</button>
                  <button className="btn btn-sm" onClick={() => { setLightboxId(detail.id); resetView() }}>全屏预览</button>
                  <button
                    className="btn btn-sm btn-primary"
                    disabled={busy || reviewing?.photoId === detail.id}
                    onClick={() => cfg?.llm_has_key ? reviewOne(detail.id) : setShowLlm(true)}
                    title={cfg?.llm_has_key ? '用大模型点评当前这张照片' : '未配置 Key，点击前往设置'}
                  >
                    {reviewing?.photoId === detail.id
                      ? '点评中…'
                      : detail.llm_review ? '重新 AI 点评' : 'AI 点评'}
                  </button>
                </div>
              </div>

              {/* 单张点评进度：阶段文案 + 实时耗时（单张任务没有可用的百分比） */}
              {reviewing?.photoId === detail.id && (
                <div className="review-progress">
                  <div className="review-bar"><i /></div>
                  <div className="review-txt">
                    <span className="review-stage">
                      {job.stage === 'llm'
                        ? (elapsed < 3 ? '正在上传图片…' : '模型正在分析这张照片…')
                        : '准备中…'}
                    </span>
                    <span className="review-elapsed">已等待 {elapsed}s</span>
                  </div>
                  <div className="review-note">
                    大模型单张通常需要 10~50 秒，期间可继续浏览其它照片。
                  </div>
                </div>
              )}

              <div className="insp-section">
                <div className="insp-label">总分</div>
                <div className="total-score">
                  <span className="total-num">{detail.total != null ? Math.round(detail.total) : '—'}</span>
                  <span className="total-den">/ 100</span>
                  {detail.category && (
                    <span className="badge badge-accent" style={{ marginLeft: 'auto' }}>
                      {cfg?.categories[detail.category] || detail.category}
                    </span>
                  )}
                </div>
              </div>

              <div className="insp-section">
                <div className="insp-label">四维明细</div>
                <div className="dims">
                  {DIM_KEYS.map((k) => {
                    const v = detail.dims[k] ?? 0
                    return (
                      <div className="dim-row" key={k}>
                        <span className="dim-name">{cfg?.dimensions[k] || k}</span>
                        <span className="dim-bar"><i style={{ width: `${Math.round(v * 100)}%` }} /></span>
                        <span className="dim-val">{Math.round(v * 100)}</span>
                      </div>
                    )
                  })}
                </div>
                {currentTemplate && (
                  <div className="weights" style={{ marginTop: 16, gridTemplateColumns: 'repeat(2,1fr)', gap: 12 }}>
                    {DIM_KEYS.map((k) => (
                      <div key={k}>
                        <div style={{ fontSize: 11, color: 'var(--text-3)' }}>{cfg?.dimensions[k]}</div>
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
                  <div className="insp-label">扣分原因</div>
                  <ul className="reasons">
                    {detail.reasons.map((r, i) => <li key={i}>{r}</li>)}
                  </ul>
                </div>
              )}

              {detail.llm_review && (
                <div className="insp-section">
                  <div className="insp-label">AI 点评</div>
                  <div className="comment">{detail.llm_review.comment}</div>
                  {detail.llm_review.issues && detail.llm_review.issues.length > 0 && (
                    <ul className="reasons" style={{ marginTop: 10 }}>
                      {detail.llm_review.issues.map((r, i) => <li key={i}>{r}</li>)}
                    </ul>
                  )}
                  <div className="insp-sub" style={{ marginTop: 10 }}>
                    tokens {detail.llm_tokens.prompt}↑ {detail.llm_tokens.completion}↓
                  </div>
                </div>
              )}

              <div className="insp-section">
                <div className="insp-label">后期建议</div>
                {detail.suggestions.length === 0 && !detail.llm_review ? (
                  <div style={{ fontSize: 12, color: 'var(--text-3)' }}>暂无建议</div>
                ) : (
                  <div className="suggest">
                    {(detail.llm_review?.post_process || []).map((s, i) => (
                      <div className="suggest-item" key={`llm-${i}`}>
                        <div className="suggest-param">{s.tool} · {s.param}</div>
                        <div className="suggest-value">{s.value}</div>
                      </div>
                    ))}
                    {detail.suggestions.map((s, i) => (
                      <div className="suggest-item" key={`local-${i}`}>
                        <div className="suggest-param">本地规则 · {s.param}</div>
                        <div className="suggest-value">{s.value}</div>
                        <div className="suggest-reason">{s.reason}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="insp-section">
                <div className="insp-label">人工覆写</div>
                <div className="override-row">
                  <select
                    className="select" value={detail.decision || 'unset'}
                    onChange={async (e) => {
                      await api.setOverride({ photo_id: detail.id, decision: e.target.value })
                      reloadDetail()
                    }}
                  >
                    <option value="unset">未指定</option>
                    <option value="keep">强制保留</option>
                    <option value="exclude">强制排除</option>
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
                    <option value="">保持原判类别</option>
                    {Object.entries(cfg?.categories || {}).map(([k, v]) => (
                      <option key={k} value={k}>{v}</option>
                    ))}
                  </select>
                </div>
                <div className="override-row" style={{ marginTop: 8 }}>
                  <input
                    className="path-input" type="number" min={0} max={100}
                    style={{ width: 100 }} value={scoreOverride}
                    placeholder="总分"
                    onChange={(e) => setScoreOverride(e.target.value)}
                  />
                  <span className="insp-sub" style={{ flex: 1 }}>0–100 分，覆写后排序/导出按此分数</span>
                  <button
                    className="btn btn-sm btn-primary" disabled={!scoreOverride}
                    onClick={async () => {
                      const v = Number(scoreOverride)
                      if (!Number.isFinite(v) || v < 0 || v > 100) {
                        notify('分数需在 0–100 之间', 'error'); return
                      }
                      try {
                        await api.setOverride({
                          photo_id: detail.id, decision: detail.decision || 'unset',
                          category: detail.category || undefined, total_score: v,
                        })
                        notify(`总分已覆写为 ${v}`)
                        reloadDetail()
                      } catch (e) { notify(String(e), 'error') }
                    }}
                  >覆写分数</button>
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
                          notify('已清除分数覆写记录，重新扫描可恢复算法分')
                          reloadDetail()
                        } catch (e) { notify(String(e), 'error') }
                      }}
                    >清除</button>
                  )}
                </div>
              </div>
            </>
          )}
        </aside>
      </div>

      {/* ============ status bar ============ */}
      <footer className="statusbar">
        <div className="status-item">照片 <b>{status?.db.photos ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">已评分 <b>{status?.db.scored ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">已分类 <b>{status?.db.classified ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">相似组 <b>{status?.db.groups ?? 0}</b></div>
        <div className="status-sep" />
        <div className="status-item">已点评 <b>{status?.db.llm_reviews ?? 0}</b></div>
        <div className="status-right">
          <div className="status-item">已选 <b>{selected.size}</b></div>
          <div className="status-item">排除 <b>{excluded.size}</b></div>
        </div>
      </footer>

      {/* ============ 导出弹窗 ============ */}
      {showExport && plan && (
        <div className="modal-backdrop" onClick={() => setShowExport(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">导出清单预览</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowExport(false)}>✕</button>
            </div>
            <div className="modal-body">
              <p className="hint">
                目标 <strong>{plan.target_dir}</strong> · 方式 <strong>{plan.mode === 'move' ? '移动（原图入回收站）' : '复制'}</strong>
                {' '}· 共 <strong>{plan.count}</strong> 张 · {plan.total_size_mb} MB
                {plan.raw_count > 0 && <> · 匹配 <strong>{plan.raw_count}</strong> 张 RAW 底片</>}
                {' '}· XMP {writeSidecar ? '导出' : '不导出'} · 报告 {writeReports ? '导出' : '不导出'}
              </p>
              {rawSourceDir && plan.raw_missing.length > 0 && (
                <div className="warn-strip" style={{ marginTop: 0, marginBottom: 12 }}>
                  <span>⚠</span>
                  <div><b>{plan.raw_missing.length} 张照片未找到同名底片</b>（不影响照片导出）。</div>
                </div>
              )}
              {plan.conflicts.length > 0 && (
                <div className="warn-strip" style={{ marginTop: 0, marginBottom: 16 }}>
                  <span>⚠</span>
                  <div><b>{plan.conflicts.length} 个同名文件</b>将被自动加后缀保存，不会覆盖已有文件。</div>
                </div>
              )}
              <table className="table">
                <thead><tr><th>文件</th><th>类别</th><th style={{ textAlign: 'right' }}>总分</th></tr></thead>
                <tbody>
                  {plan.items.slice(0, 60).map((it) => (
                    <tr key={it.photo_id}>
                      <td>{it.rel_path}</td>
                      <td>{cfg?.categories[it.category || ''] || it.category || '—'}</td>
                      <td className="num">{Math.round(it.total)}</td>
                    </tr>
                  ))}
                  {plan.raw_items.slice(0, 60).map((it) => (
                    <tr key={`raw-${it.photo_id}`} className="raw-row">
                      <td>{it.rel_path} <span className="raw-tag">RAW 底片</span></td>
                      <td>—</td>
                      <td className="num">—</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {plan.items.length > 60 && (
                <div style={{ marginTop: 12, fontSize: 12, color: 'var(--text-3)' }}>
                  其余 {plan.items.length - 60} 张省略
                </div>
              )}
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={() => setShowExport(false)}>取消</button>
              <button className="btn btn-primary" onClick={doExport} disabled={busy || plan.count === 0}>
                执行导出（{plan.count} 张）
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
              <span className="modal-title">大模型设置</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowLlm(false)}>✕</button>
            </div>
            <div className="modal-body">
              <div style={{ marginBottom: 20 }}>
                <label className="field-label">服务商预设</label>
                <select
                  className="select" style={{ width: '100%', height: 38 }}
                  value=""
                  onChange={(e) => {
                    const p = cfg.presets.find((x) => x.base_url === e.target.value)
                    if (p) setCfg((c) => c ? { ...c, llm_base_url: p.base_url, llm_model: p.model } : c)
                  }}
                >
                  <option value="">选择预设…</option>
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
                <label className="field-label">模型</label>
                <input
                  className="path-input" style={{ width: '100%' }} value={cfg.llm_model}
                  onChange={(e) => setCfg((c) => c ? { ...c, llm_model: e.target.value } : c)}
                />
              </div>
              <div>
                <label className="field-label">API Key</label>
                <input
                  className="path-input" style={{ width: '100%' }} type="password"
                  value={(cfg as any).llm_api_key || ''}
                  placeholder={cfg.llm_has_key ? '已配置（留空则保持不变）' : 'sk-...'}
                  onChange={(e) => setCfg((c) => c ? { ...c, llm_api_key: e.target.value } : c)}
                />
                <label className="remember-key" style={{ marginTop: 10 }}>
                  <input type="checkbox" checked={rememberKey}
                    onChange={(e) => setRememberKey(e.target.checked)} />
                  <span>记住 API Key（写入本机配置，重启后 AI 点评可直接用）</span>
                </label>
                <div className="insp-sub" style={{ marginTop: 6 }}>
                  {rememberKey
                    ? 'Key 将以 0600 权限保存在本机 ~/.photocurator/settings.json，不会上传或写入数据库。'
                    : '默认仅保存在服务端内存，重启后需重新填写；勾选「记住」可免重填。'}
                </div>
              </div>
            </div>
            <div className="modal-foot">
              <button className="btn" onClick={() => setShowLlm(false)}>取消</button>
              <button className="btn btn-primary" onClick={async () => {
                try {
                  await api.setConfig({
                    llm_base_url: cfg.llm_base_url, llm_model: cfg.llm_model,
                    llm_api_key: (cfg as any).llm_api_key, use_llm: cfg.use_llm,
                    remember_key: rememberKey,
                  })
                  notify(rememberKey ? '已保存，Key 将在本机保留' : '已保存')
                  setShowLlm(false)
                } catch (e) { notify(String(e), 'error') }
              }}>保存</button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 设计规范弹窗 ============ */}
      {showSpec && (
        <div className="modal-backdrop" onClick={() => setShowSpec(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="modal-title">设计规范速查</span>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowSpec(false)}>✕</button>
            </div>
            <div className="modal-body">
              <div style={{ display: 'grid', gap: 20 }}>
                <div>
                  <div className="insp-label">色彩</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>
                    OKLCH 暖调中性灰（chroma 0.005–0.012，色相 60–70）+ 墨黑 + 单一朱红强调。
                    强调色视觉权重约 10%，只用于入选状态、当前步骤、主操作与焦点环。
                  </p>
                </div>
                <div>
                  <div className="insp-label">字体</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>
                    三族分工：展示衬线（Iowan Old Style / Songti SC）· UI 系统无衬线（Segoe UI Variable / PingFang SC）
                    · 数值 DIN（Bahnschrift）。分数启用 tabular-nums 对齐。
                  </p>
                </div>
                <div>
                  <div className="insp-label">空间</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>
                    4pt 基准（4/8/12/16/24/32/48），开放网格 + 1px 细线分区，不用卡片套卡片。
                    照片网格用自适应列数。
                  </p>
                </div>
                <div>
                  <div className="insp-label">无障碍</div>
                  <p style={{ fontSize: 12, lineHeight: 1.8, color: 'var(--text-2)' }}>
                    WCAG AA 对比度、完整键盘可达、状态由形状 + 文字而非仅颜色表达、
                    2px 焦点环、遵循 prefers-reduced-motion。
                  </p>
                </div>
              </div>
            </div>
            <div className="modal-foot">
              <button className="btn btn-primary" onClick={() => setShowSpec(false)}>知道了</button>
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
                展开相似组（{ctxMenu.photo.group_size} 张） <span>选择导出哪一张</span>
              </button>
            )}
            <button onClick={() => openInfo(ctxMenu.photo)}>
              图片详细信息 <span>拍摄参数 · 文件大小</span>
            </button>
            <button onClick={() => { setLightboxId(ctxMenu.photo.id); resetView(); setCtxMenu(null) }}>
              全屏预览原图 <span>ESC 退出 · ←→ 切换</span>
            </button>
            <div className="ctx-sep" />
            <button onClick={() => { toggleSelect(ctxMenu.photo.id); setCtxMenu(null) }}>
              {selected.has(ctxMenu.photo.id) ? '取消勾选' : '加入勾选'}
            </button>
            <button onClick={() => { toggleExclude(ctxMenu.photo.id); setCtxMenu(null) }}>
              {excluded.has(ctxMenu.photo.id) ? '恢复图片' : '排除图片'}
            </button>
          </div>
        </>
      )}

      {/* ============ 图片详细信息 ============ */}
      {showInfo && detail && (
        <div className="modal-backdrop" onClick={() => setShowInfo(false)}>
          <div className="modal info-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <h3 className="modal-title">图片详细信息</h3>
              <button className="icon-btn" style={{ marginLeft: 'auto' }} onClick={() => setShowInfo(false)}>✕</button>
            </div>
            <div className="info-body">
              <div className="info-preview">
                <img src={`/api/preview/${detail.id}`} alt={detail.rel_path} />
              </div>
              <div className="info-fields">
                <div className="info-group-title">文件</div>
                <div className="info-grid">
                  <div className="info-k">文件名</div><div className="info-v">{detail.rel_path.split(/[\\/]/).pop()}</div>
                  <div className="info-k">完整路径</div><div className="info-v info-path" title={detail.path}>{detail.path}</div>
                  <div className="info-k">文件大小</div><div className="info-v">{formatSize(detail.exif.file_size)}</div>
                  <div className="info-k">像素尺寸</div><div className="info-v">{detail.width} × {detail.height}</div>
                  <div className="info-k">格式</div><div className="info-v">{detail.format?.toUpperCase() || '—'}</div>
                </div>
                <div className="info-group-title">拍摄参数</div>
                <div className="info-grid">
                  {([
                    ['拍摄时间', detail.exif.taken_at],
                    ['相机', detail.exif.camera],
                    ['镜头', detail.exif.lens],
                    ['焦距', detail.exif.focal_length != null ? `${detail.exif.focal_length} mm` : null],
                    ['等效焦距', detail.exif.focal_length_35mm != null ? `${detail.exif.focal_length_35mm} mm` : null],
                    ['光圈', detail.exif.aperture != null ? `f/${detail.exif.aperture}` : null],
                    ['快门', detail.exif.shutter],
                    ['ISO', detail.exif.iso],
                    ['曝光补偿', detail.exif.exposure_bias != null ? `${detail.exif.exposure_bias > 0 ? '+' : ''}${detail.exif.exposure_bias} EV` : null],
                    ['曝光模式', detail.exif.exposure_program],
                    ['测光模式', detail.exif.metering_mode],
                    ['白平衡', detail.exif.white_balance],
                    ['闪光灯', detail.exif.flash],
                    ['色彩空间', detail.exif.color_space],
                    ['机身序列号', detail.exif.body_serial],
                    ['快门次数', detail.exif.shutter_count != null ? `${detail.exif.shutter_count} 次` : '未记录（相机未写入）'],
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
              <button onClick={() => { setShowInfo(false); setLightboxId(detail.id); resetView() }}>全屏预览</button>
              <button className="btn btn-primary" onClick={() => setShowInfo(false)}>关闭</button>
            </div>
          </div>
        </div>
      )}

      {/* ============ 全屏原图预览 ============ */}
      {lightboxId != null && (
        <div className="lightbox" onClick={() => setLightboxId(null)}>
          <div className="lightbox-bar" onClick={(e) => e.stopPropagation()}>
            <span className="lightbox-title">
              {photos[lightboxIndex]?.name || `#${lightboxId}`}
              <span className="lightbox-count">{lightboxIndex + 1} / {photos.length}</span>
            </span>
            <div className="lightbox-actions">
              <button onClick={() => zoomAt(1 / 1.2)} title="缩小">−</button>
              <span className="lightbox-zoom">{Math.round(lightboxZoom * 100)}%</span>
              <button onClick={() => zoomAt(1.2)} title="放大">+</button>
              {lightboxZoom !== 1 && <button onClick={resetView} title="还原 (0)">⤢</button>}
              <button onClick={() => setLightboxId(null)} title="关闭 ESC">✕</button>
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
            <button className="lightbox-nav prev" onClick={() => stepLightbox(-1)} disabled={photos.length < 2} title="上一张 ←">‹</button>
            <img
              src={`/api/preview/${lightboxId}`}
              alt="原图预览"
              className={lightboxZoom > 1 ? 'zoomed' : ''}
              style={{ transform: `translate(${lightboxPan.x}px, ${lightboxPan.y}px) scale(${lightboxZoom})` }}
              onDoubleClick={(e) => { e.stopPropagation(); resetView() }}
              draggable={false}
            />
            <button className="lightbox-nav next" onClick={() => stepLightbox(1)} disabled={photos.length < 2} title="下一张 →">›</button>
          </div>
          <div className="lightbox-hint" onClick={(e) => e.stopPropagation()}>
            滚轮缩放 · 放大后按住拖动 · 双击还原 · ESC 关闭 · ← → 切换
          </div>
        </div>
      )}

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
