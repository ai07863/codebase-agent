/* =========================================================
   CodeBase Agent — Frontend Application Logic
   ========================================================= */

const API = window.location.origin;

// ===== State =====
let currentTheme = 'dark';
let activeRepo = '';
let repoListCache = [];
let conversations = [];
const PANES = ['A', 'B'];
const paneState = {
  A: { convId: null, repo: null, abortCtrl: null },
  B: { convId: null, repo: null, abortCtrl: null },
};
let focusedPane = 'A';
let singlePane = false;

// Viewer state
let viewerState = { repo: '', path: '', start: 1, end: 0, firstLine: 1, totalLines: 0, content: '' };

// Diagram zoom state
let diagramSvg = null;
let diagramBase = { w: 0, h: 0 };
let diagramScale = 1;

// Graph state
let graphCache = null;
let graphMode = 'drill';
let graphNetwork = null;
let nodesDS = null;
let edgesDS = null;
let networkContainer = null;
let drillStack = [{ kind: 'root' }];
let nodeById = new Map();
let funcsByFile = new Map();
let allFiles = [];
let fileEdgeList = [];
let callersOf = new Map();
let calleesOf = new Map();

// ===== Utilities & Sanitization =====
function escapeHtml(text) {
  return String(text ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function sanitizeHtml(html) {
  if (!window.DOMPurify) return escapeHtml(html);
  try {
    return DOMPurify.sanitize(html, {
      USE_PROFILES: { html: true, svg: true, svgFilters: true },
    });
  } catch (e) {
    console.error('sanitize failed', e);
    return escapeHtml(html);
  }
}

function renderAnswer(md) {
  const text = String(md || '');
  if (window.marked) {
    try {
      return sanitizeHtml(marked.parse(text, { breaks: true, gfm: true }));
    } catch (e) {
      console.error(e);
    }
  }
  return escapeHtml(text).replace(/\n/g, '<br>');
}

let _toastTimer = null;
function showToast(msg) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
}

async function copyText(text, label = '已复制到剪贴板') {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    showToast(label);
  } catch (e) {
    showToast('复制失败');
  }
}

async function apiPost(path, body) {
  const r = await fetch(API + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(err.detail || r.statusText);
  }
  return r.json();
}

async function apiGet(path) {
  const r = await fetch(API + path);
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(err.detail || r.statusText);
  }
  return r.json();
}

async function apiDelete(path) {
  const r = await fetch(API + path, { method: 'DELETE' });
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(err.detail || r.statusText);
  }
  return r.json();
}

// ===== Theme & Navigation =====
function initMermaid(theme) {
  if (!window.mermaid) return;
  mermaid.initialize({
    startOnLoad: false,
    theme: theme === 'light' ? 'default' : 'dark',
    securityLevel: 'strict',
  });
}

function setTheme(theme) {
  const valid = ['dark', 'light', 'dopamine'].includes(theme) ? theme : 'dark';
  currentTheme = valid;
  document.documentElement.dataset.theme = valid;
  document.querySelectorAll('.theme-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.themeBtn === valid);
  });
  try { localStorage.setItem('cba.theme', valid); } catch (e) {}
  initMermaid(valid);
  if (graphCache && document.getElementById('tab-graph').classList.contains('active')) {
    renderCurrentGraph();
  }
}

function switchTab(name) {
  const target = document.getElementById('tab-' + name);
  if (!target) return;
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === name);
  });
  target.classList.add('active');
  try { history.replaceState(null, '', '#' + name); } catch (e) {}
  if (name === 'graph' && activeRepo && (!graphCache || graphCache._repo !== activeRepo)) {
    loadGraph();
  }
}

function setActiveRepo(name, opts = {}) {
  activeRepo = name || '';
  const sel = document.getElementById('globalRepo');
  if (sel && sel.value !== activeRepo) sel.value = activeRepo;
  const qaBadge = document.getElementById('qaActiveRepoBadge');
  if (qaBadge) qaBadge.textContent = activeRepo ? '当前仓库：' + activeRepo : '未选择仓库';
  const graphBadge = document.getElementById('graphRepoBadge');
  if (graphBadge) graphBadge.textContent = activeRepo ? '当前仓库：' + activeRepo : '未选择仓库';
  try {
    if (activeRepo) localStorage.setItem('cba.repo', activeRepo);
  } catch (e) {}
  renderRepoList();
  if (!opts.skipGraphReload && activeRepo && document.getElementById('tab-graph').classList.contains('active')) {
    loadGraph();
  }
}

// ===== Tab 1: Repo Management & Async Tasks =====
async function pollTask(taskId, onTick) {
  while (true) {
    await new Promise(r => setTimeout(r, 1000));
    const task = await apiGet(`/tasks/${encodeURIComponent(taskId)}`);
    if (onTick) onTick(task);
    if (task.status === 'done') return task.result;
    if (task.status === 'failed') throw new Error(task.error || '分析失败');
  }
}

function setAnalyzeProgress(show, text = '', pct = 0) {
  const wrap = document.getElementById('analyzeProgress');
  const txt = document.getElementById('analyzeProgressText');
  const fill = document.getElementById('analyzeProgressFill');
  if (!wrap) return;
  wrap.classList.toggle('show', !!show);
  if (txt) txt.textContent = text;
  if (fill) fill.style.width = Math.max(5, Math.min(100, pct)) + '%';
}

async function analyzeRepo() {
  const btn = document.getElementById('analyzeBtn');
  const result = document.getElementById('analyzeResult');
  const url = (document.getElementById('repoUrl').value || '').trim();
  const branch = (document.getElementById('repoBranch').value || '').trim();
  const refresh = !!document.getElementById('repoRefresh').checked;
  if (!url) return;

  btn.disabled = true;
  btn.textContent = '分析中...';
  result.innerHTML = '';
  setAnalyzeProgress(true, '已提交后台任务，正在排队...', 18);

  try {
    const payload = { repo_url: url, refresh: refresh };
    if (branch) payload.branch = branch;
    const submitted = await apiPost('/repos/analyze/async', payload);
    setAnalyzeProgress(true, `${submitted.repo_name}：正在克隆、AST 解析与构建向量索引...`, 52);

    const data = await pollTask(submitted.task_id, (task) => {
      if (task.status === 'running') {
        setAnalyzeProgress(true, `${task.repo_name}：正在解析源码并构建混合索引...`, 72);
      }
    });
    setAnalyzeProgress(true, `${data.repo_name}：分析完成`, 100);
    setTimeout(() => setAnalyzeProgress(false), 1200);

    const safeName = escapeHtml(data.repo_name);
    if (data.nodes_count === 0) {
      result.innerHTML = `<span class="badge badge-warn">⚠ ${safeName}：未找到可解析代码（支持 Python / Go / JS / TS）</span>`;
    } else {
      result.innerHTML = `<span class="badge badge-ok">✓ ${safeName}：已索引 ${Number(data.nodes_count) || 0} 个代码节点</span>`;
    }
    await loadRepos();
    setActiveRepo(data.repo_name);
    showToast(`仓库 ${data.repo_name} 分析完成`);
  } catch (e) {
    setAnalyzeProgress(false);
    result.innerHTML = '';
    const err = document.createElement('span');
    err.className = 'badge badge-danger';
    err.textContent = '分析失败：' + e.message;
    result.appendChild(err);
  } finally {
    btn.disabled = false;
    btn.textContent = '开始分析';
  }
}

async function refreshRepo(name, btnEl) {
  if (btnEl) {
    btnEl.disabled = true;
    btnEl.textContent = '刷新中...';
  }
  try {
    const submitted = await apiPost(`/repos/${encodeURIComponent(name)}/refresh`, {});
    const data = await pollTask(submitted.task_id);
    showToast(`${name} 已刷新（${Number(data.nodes_count) || 0} 节点）`);
    if (graphCache && graphCache._repo === name) graphCache = null;
    await loadRepos();
  } catch (e) {
    showToast('刷新失败：' + e.message);
  } finally {
    if (btnEl) {
      btnEl.disabled = false;
      btnEl.textContent = '刷新';
    }
  }
}

async function deleteRepo(name) {
  if (!confirm(`确认删除仓库 "${name}" 及其本地克隆、向量索引和关联对话历史？此操作不可恢复。`)) return;
  try {
    await apiDelete(`/repos/${encodeURIComponent(name)}`);
    if (activeRepo === name) setActiveRepo('');
    if (graphCache && graphCache._repo === name) graphCache = null;
    PANES.forEach(p => { if (paneState[p].repo === name) newConversationForPane(p); });
    await Promise.all([loadRepos(), loadConversations()]);
    showToast(`已删除仓库 ${name}`);
  } catch (e) {
    showToast('删除失败：' + e.message);
  }
}

function renderRepoList() {
  const list = document.getElementById('repoList');
  if (!list) return;
  list.innerHTML = '';
  if (!repoListCache.length) {
    const li = document.createElement('li');
    li.className = 'conv-empty';
    li.textContent = '暂无已分析仓库，请在左侧输入 GitHub 仓库地址开始';
    list.appendChild(li);
    return;
  }
  repoListCache.forEach(r => {
    const li = document.createElement('li');
    li.className = 'repo-item' + (r.name === activeRepo ? ' active-repo' : '');

    const meta = document.createElement('div');
    meta.className = 'repo-meta';
    const nameEl = document.createElement('div');
    nameEl.className = 'repo-name';
    nameEl.textContent = r.name;
    const countEl = document.createElement('div');
    countEl.className = 'repo-count';
    countEl.textContent = r.nodes_count != null ? `${Number(r.nodes_count)} 个节点已加载` : '按需加载索引';
    meta.append(nameEl, countEl);

    const actions = document.createElement('div');
    actions.className = 'repo-actions';

    const qaBtn = document.createElement('button');
    qaBtn.className = 'btn-xs';
    qaBtn.textContent = '问答';
    qaBtn.onclick = () => { setActiveRepo(r.name); switchTab('qa'); };

    const gBtn = document.createElement('button');
    gBtn.className = 'btn-ghost btn-xs';
    gBtn.textContent = '依赖图';
    gBtn.onclick = () => { setActiveRepo(r.name, { skipGraphReload: true }); switchTab('graph'); loadGraph(); };

    const refBtn = document.createElement('button');
    refBtn.className = 'btn-ghost btn-xs';
    refBtn.textContent = '刷新';
    refBtn.onclick = () => refreshRepo(r.name, refBtn);

    const delBtn = document.createElement('button');
    delBtn.className = 'btn-danger btn-xs';
    delBtn.textContent = '删除';
    delBtn.onclick = () => deleteRepo(r.name);

    actions.append(qaBtn, gBtn, refBtn, delBtn);
    li.append(meta, actions);
    list.appendChild(li);
  });
}

async function loadRepos() {
  try {
    repoListCache = await apiGet('/repos');
    const sel = document.getElementById('globalRepo');
    if (sel) {
      sel.innerHTML = '';
      const def = document.createElement('option');
      def.value = '';
      def.textContent = repoListCache.length ? '选择仓库...' : '暂无仓库';
      sel.appendChild(def);
      repoListCache.forEach(r => {
        const opt = document.createElement('option');
        opt.value = r.name;
        opt.textContent = r.nodes_count != null ? `${r.name} (${Number(r.nodes_count)})` : r.name;
        sel.appendChild(opt);
      });
    }
    const saved = (() => { try { return localStorage.getItem('cba.repo') || ''; } catch (e) { return ''; } })();
    const exists = name => repoListCache.some(r => r.name === name);
    if (activeRepo && exists(activeRepo)) {
      setActiveRepo(activeRepo, { skipGraphReload: true });
    } else if (saved && exists(saved)) {
      setActiveRepo(saved, { skipGraphReload: true });
    } else if (repoListCache.length) {
      setActiveRepo(repoListCache[0].name, { skipGraphReload: true });
    } else {
      setActiveRepo('', { skipGraphReload: true });
    }
  } catch (e) {
    console.error(e);
  }
}

// ===== Code Block Copy / File Links / Mermaid =====
function enhanceCodeBlocks(container) {
  container.querySelectorAll('pre').forEach(pre => {
    if (pre.parentElement && pre.parentElement.classList.contains('code-block-wrap')) return;
    if (pre.querySelector('code.language-mermaid')) return;
    const wrap = document.createElement('div');
    wrap.className = 'code-block-wrap';
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-code-btn';
    btn.textContent = '复制';
    btn.onclick = async () => {
      const code = pre.querySelector('code');
      await copyText(code ? code.textContent : pre.textContent, '代码已复制');
      btn.textContent = '已复制 ✓';
      setTimeout(() => { btn.textContent = '复制'; }, 1500);
    };
    wrap.appendChild(btn);
  });
}

const FILE_REF_RE = /^(?:[.\w]+[/\\])*[\w.-]+\.(?:py|js|ts|tsx|jsx|go|java|rb|rs|cs|kt|php|swift|scala|md|json|ya?ml|toml|ini|cfg|txt|sh)(?::(\d+)(?:-(\d+))?)?$/;

function linkifyFileRefs(container) {
  container.querySelectorAll('code').forEach(code => {
    if (code.closest('pre')) return;
    const m = FILE_REF_RE.exec(code.textContent.trim());
    if (!m) return;
    const full = code.textContent.trim();
    const path = full.replace(/:\d+(?:-\d+)?$/, '');
    code.classList.add('file-link');
    code.dataset.path = path;
    code.dataset.start = m[1] || '1';
    code.dataset.end = m[2] || '';
    code.title = '点击查看源码：' + path;
  });
}

async function renderMermaidBlocks(container) {
  if (!window.mermaid) return;
  const blocks = container.querySelectorAll('pre > code.language-mermaid');
  for (const code of blocks) {
    const src = code.textContent;
    const id = 'mmd-' + Math.random().toString(36).slice(2);
    try {
      const { svg } = await mermaid.render(id, src);
      const holder = document.createElement('div');
      holder.className = 'mermaid mermaid-clickable';
      holder.title = '点击放大 / 独立查看';
      holder.innerHTML = sanitizeHtml(svg);
      holder.addEventListener('click', () => openDiagram(src));
      code.parentElement.replaceWith(holder);
    } catch (e) {
      console.error('mermaid render failed', e);
    }
  }
}

// ===== Diagram Modal =====
async function openDiagram(src) {
  const overlay = document.getElementById('diagramViewer');
  const body = document.getElementById('diagramBody');
  overlay.classList.add('open');
  body.innerHTML = '<div style="color:var(--muted);padding:12px">渲染中...</div>';
  diagramSvg = null;
  try {
    const { svg } = await mermaid.render('diagram-' + Date.now(), src);
    body.innerHTML = sanitizeHtml(svg);
    diagramSvg = body.querySelector('svg');
    const vb = diagramSvg && diagramSvg.viewBox && diagramSvg.viewBox.baseVal;
    diagramBase = { w: (vb && vb.width) || 800, h: (vb && vb.height) || 600 };
    diagramScale = 1;
    if (diagramSvg) {
      diagramSvg.removeAttribute('style');
      applyDiagramZoom();
    }
  } catch (e) {
    body.innerHTML = '';
    const err = document.createElement('div');
    err.style.cssText = 'color:var(--danger);padding:12px';
    err.textContent = '渲染失败：' + e.message;
    body.appendChild(err);
  }
}

function applyDiagramZoom() {
  if (!diagramSvg) return;
  const w = Math.round(diagramBase.w * diagramScale);
  const h = Math.round(diagramBase.h * diagramScale);
  diagramSvg.setAttribute('width', w);
  diagramSvg.setAttribute('height', h);
  diagramSvg.style.width = w + 'px';
  diagramSvg.style.height = h + 'px';
  const z = document.getElementById('diagramZoom');
  if (z) z.textContent = Math.round(diagramScale * 100) + '%';
}

function zoomDiagram(dir) {
  if (dir === 0) diagramScale = 1;
  else diagramScale = Math.min(6, Math.max(0.2, diagramScale + dir * 0.2));
  applyDiagramZoom();
}

function closeDiagram() {
  document.getElementById('diagramViewer').classList.remove('open');
  diagramSvg = null;
}

function initDiagramViewer() {
  const body = document.getElementById('diagramBody');
  if (!body) return;
  body.addEventListener('wheel', (e) => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    zoomDiagram(e.deltaY < 0 ? 1 : -1);
  }, { passive: false });
  let dragging = false, sx = 0, sy = 0, sl = 0, st = 0;
  body.addEventListener('mousedown', (e) => {
    if (e.button !== 0) return;
    dragging = true;
    body.classList.add('dragging');
    sx = e.clientX; sy = e.clientY; sl = body.scrollLeft; st = body.scrollTop;
    e.preventDefault();
  });
  window.addEventListener('mouseup', () => { dragging = false; body.classList.remove('dragging'); });
  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    body.scrollLeft = sl - (e.clientX - sx);
    body.scrollTop = st - (e.clientY - sy);
  });
}

// ===== File Viewer Modal (with search, paging, copy) =====
function closeViewer() {
  document.getElementById('viewer').classList.remove('open');
}

function renderViewerLines() {
  const body = document.getElementById('viewerBody');
  const kw = (document.getElementById('viewerSearch').value || '').trim().toLowerCase();
  const lines = viewerState.content.split(/\r?\n/);
  const frag = document.createDocumentFragment();
  let firstMatch = null;
  lines.forEach((text, i) => {
    const n = i + viewerState.firstLine;
    const isRangeHl = n >= viewerState.start && (viewerState.end === 0 || n <= viewerState.end);
    const isKwMatch = kw && text.toLowerCase().includes(kw);
    const row = document.createElement('div');
    row.className = 'code-line' + (isKwMatch ? ' match-hl' : (isRangeHl ? ' hl' : ''));
    if (isKwMatch && !firstMatch) firstMatch = row;
    const ln = document.createElement('span');
    ln.className = 'ln';
    ln.textContent = String(n);
    const lc = document.createElement('span');
    lc.className = 'lc';
    lc.textContent = text;
    row.append(ln, lc);
    frag.appendChild(row);
  });
  body.innerHTML = '';
  body.appendChild(frag);
  const target = firstMatch || body.querySelector('.code-line.hl');
  if (target) target.scrollIntoView({ block: 'center' });

  const prevBtn = document.getElementById('viewerPrevBtn');
  const nextBtn = document.getElementById('viewerNextBtn');
  const lastShown = viewerState.firstLine + lines.length - 1;
  if (prevBtn) prevBtn.disabled = viewerState.firstLine <= 1;
  if (nextBtn) nextBtn.disabled = lastShown >= viewerState.totalLines;
}

function filterViewerLines() {
  if (viewerState.content) renderViewerLines();
}

function copyViewerCode() {
  if (viewerState.content) copyText(viewerState.content, '已复制当前源码窗口');
}

function pageViewer(dir) {
  const step = 300;
  const nextStart = dir < 0
    ? Math.max(1, viewerState.firstLine - step)
    : Math.min(viewerState.totalLines, viewerState.firstLine + step);
  openViewer(viewerState.path, nextStart, 0, viewerState.repo);
}

async function openViewer(path, start, end, repoOverride) {
  const repo = repoOverride || activeRepo;
  if (!repo) { showToast('请先选择仓库'); return; }
  const overlay = document.getElementById('viewer');
  const body = document.getElementById('viewerBody');
  const searchInput = document.getElementById('viewerSearch');
  if (searchInput) searchInput.value = '';
  document.getElementById('viewerPath').textContent = `${repo} / ${path}` + (start && String(start) !== '1' ? ':' + start : '');
  body.innerHTML = '<div style="padding:14px;color:var(--muted)">加载源码中...</div>';
  overlay.classList.add('open');
  try {
    const qs = new URLSearchParams({ path: path, start: start || 1 });
    if (end) qs.set('end', end);
    const data = await apiGet(`/repos/${encodeURIComponent(repo)}/file?` + qs.toString());
    viewerState = {
      repo: repo,
      path: path,
      start: Math.max(1, parseInt(data.start, 10) || 1),
      end: parseInt(data.end, 10) || 0,
      firstLine: Math.max(1, parseInt(data.first_line, 10) || 1),
      totalLines: parseInt(data.total_lines, 10) || 0,
      content: data.content || '',
    };
    renderViewerLines();
  } catch (e) {
    body.innerHTML = '';
    const err = document.createElement('div');
    err.style.cssText = 'padding:14px;color:var(--danger)';
    err.textContent = '无法打开文件：' + e.message;
    body.appendChild(err);
  }
}

// ===== Metrics & Traces Modal =====
function fmtPct(x) { return x === null || x === undefined ? '—' : (x * 100).toFixed(0) + '%'; }
function fmtNum(x) { return x === null || x === undefined ? '—' : String(x); }

function closeMetrics() {
  document.getElementById('metricsModal').classList.remove('open');
}

function openMetrics() {
  document.getElementById('metricsModal').classList.add('open');
  loadMetrics(7);
}

async function loadMetrics(days) {
  document.querySelectorAll('.metrics-range-btn').forEach(b => {
    const isAct = Number(b.dataset.days) === days;
    b.classList.toggle('btn-ghost', !isAct);
  });
  const body = document.getElementById('metricsBody');
  body.innerHTML = '<div style="color:var(--muted)">加载观测数据中...</div>';
  try {
    const [m, traces] = await Promise.all([
      apiGet(`/metrics/summary?days=${days}`),
      apiGet('/traces?limit=15').catch(() => []),
    ]);
    body.innerHTML = '';

    // KPI grid
    const kpiGrid = document.createElement('div');
    kpiGrid.className = 'kpi-grid';
    const kpis = [
      ['问答次数', fmtNum(m.queries), `缓存命中 ${fmtPct(m.cache_rate)}`],
      ['成功率', fmtPct(m.success_rate), `错误 ${fmtNum(m.llm_errors)} / 降级 ${fmtNum(m.fallbacks)}`],
      ['延迟 P50 / P95', m.latency_p50_ms == null ? '—' : `${m.latency_p50_ms}ms`, m.latency_p95_ms == null ? 'P95 —' : `P95 ${m.latency_p95_ms}ms`],
      ['用户好评率', fmtPct(m.feedback_good_rate), `👍 ${m.feedback_up || 0} / 👎 ${m.feedback_down || 0}`],
      ['平均上下文', m.avg_context_chars == null ? '—' : `${m.avg_context_chars}`, '字符 / 次'],
      ['估算成本', `$${Number(m.cost_total || 0).toFixed(4)}`, m.budget_usd > 0 ? `预算 $${m.budget_usd}` : '未设预算上限'],
    ];
    kpis.forEach(([label, val, sub]) => {
      const c = document.createElement('div');
      c.className = 'kpi-card';
      c.innerHTML = `<div class="kpi-label">${escapeHtml(label)}</div><div class="kpi-value">${escapeHtml(val)}</div><div class="kpi-sub">${escapeHtml(sub)}</div>`;
      kpiGrid.appendChild(c);
    });
    body.appendChild(kpiGrid);

    // Budget progress bar if configured
    if (m.budget_usd > 0 && m.budget_used_pct != null) {
      const pct = Math.min(100, Math.round(m.budget_used_pct * 100));
      const box = document.createElement('div');
      box.className = 'kpi-card';
      const cls = pct >= 90 ? 'danger' : (pct >= 70 ? 'warn' : '');
      box.innerHTML = `<div style="display:flex;justify-content:space-between;font-size:12px"><span>预算消耗进度</span><span class="mono">${pct}%</span></div><div class="budget-bar"><div class="budget-fill ${cls}" style="width:${pct}%"></div></div>`;
      body.appendChild(box);
    }

    // Route distribution
    const routeEntries = Object.entries(m.routes || {});
    if (routeEntries.length) {
      const rWrap = document.createElement('div');
      rWrap.style.cssText = 'display:flex;align-items:center;gap:8px;flex-wrap:wrap';
      const title = document.createElement('span');
      title.style.cssText = 'font-size:12px;color:var(--muted)';
      title.textContent = '路由分布：';
      rWrap.appendChild(title);
      routeEntries.forEach(([k, v]) => {
        const b = document.createElement('span');
        b.className = 'badge badge-primary';
        b.textContent = `${k}: ${v}`;
        rWrap.appendChild(b);
      });
      body.appendChild(rWrap);
    }

    // Recent traces table
    const secTitle = document.createElement('h3');
    secTitle.style.cssText = 'font-size:13.5px;margin-top:4px';
    secTitle.textContent = `最近 Query Traces（${traces.length} 条）`;
    body.appendChild(secTitle);

    if (!traces.length) {
      const empty = document.createElement('div');
      empty.style.cssText = 'color:var(--muted);font-size:12.5px';
      empty.textContent = '暂无查询记录。';
      body.appendChild(empty);
    } else {
      const table = document.createElement('table');
      table.className = 'data-table';
      table.innerHTML = '<thead><tr><th>仓库</th><th>问题</th><th>路由</th><th>耗时</th><th>状态</th></tr></thead><tbody></tbody>';
      const tbody = table.querySelector('tbody');
      traces.forEach(t => {
        const tr = document.createElement('tr');
        const tdRepo = document.createElement('td');
        tdRepo.className = 'mono';
        tdRepo.textContent = t.repo || '-';

        const tdQ = document.createElement('td');
        tdQ.textContent = (t.question || '').slice(0, 80);

        const tdRoute = document.createElement('td');
        tdRoute.innerHTML = `<span class="badge">${escapeHtml(t.route || '-')}</span>`;

        const tdLat = document.createElement('td');
        tdLat.className = 'mono';
        tdLat.textContent = t.llm_latency_ms != null ? `${t.llm_latency_ms}ms` : '—';

        const tdSt = document.createElement('td');
        const stBadge = document.createElement('span');
        if (t.cached) {
          stBadge.className = 'badge badge-primary';
          stBadge.textContent = '缓存';
        } else if (t.fallback || t.llm_ok === 0) {
          stBadge.className = 'badge badge-danger';
          stBadge.textContent = '降级/失败';
        } else {
          stBadge.className = 'badge badge-ok';
          stBadge.textContent = '正常';
        }
        tdSt.appendChild(stBadge);
        tr.append(tdRepo, tdQ, tdRoute, tdLat, tdSt);
        tbody.appendChild(tr);
      });
      body.appendChild(table);
    }
  } catch (e) {
    body.innerHTML = '';
    const err = document.createElement('div');
    err.style.cssText = 'color:var(--danger)';
    err.textContent = '加载观测数据失败：' + e.message;
    body.appendChild(err);
  }
}

// ===== Tab 2: QA Workspace =====
const PROMPT_CHIPS = {
  A: [
    '梳理这个项目的整体架构和模块划分，并画一张 Mermaid 流程图',
    '核心入口文件和主要请求/执行链路是什么？',
    '有哪些关键环境变量和配置项？',
  ],
  B: [
    '核心函数是怎么实现错误恢复与降级的？',
    '数据是如何持久化存储和检索的？',
    '有哪些安全校验和边界保护逻辑？',
  ],
};

function paneEl(id) { return document.querySelector('.qa-pane[data-pane="' + id + '"]'); }
function paneBox(id) { return document.getElementById('chatBox' + id); }
function paneInput(id) { return document.getElementById('qaInput' + id); }
function paneSendBtn(id) { return document.getElementById('qaSend' + id); }
function dotsEl(id) { return document.getElementById('dots' + id); }

function setFocusedPane(id) {
  focusedPane = id;
  PANES.forEach(p => {
    const el = paneEl(p);
    if (el) el.classList.toggle('focused', p === id);
  });
}

function anyPaneHasConv(id) {
  return PANES.some(p => paneState[p].convId === id);
}

function clearDots(paneId) {
  const d = dotsEl(paneId);
  if (d) d.innerHTML = '';
}

function addDot(paneId, bubble) {
  const rail = dotsEl(paneId);
  if (!rail) return;
  const dot = document.createElement('span');
  dot.className = 'dot';
  dot.title = (bubble.textContent || '').slice(0, 48);
  dot.onclick = () => {
    rail.querySelectorAll('.dot').forEach(d => d.classList.remove('active'));
    dot.classList.add('active');
    bubble.scrollIntoView({ block: 'start', behavior: 'smooth' });
  };
  rail.appendChild(dot);
}

function autoResizeTextarea(ta) {
  if (!ta) return;
  ta.style.height = 'auto';
  ta.style.height = Math.min(160, Math.max(40, ta.scrollHeight)) + 'px';
}

function renderEmptyPane(paneId) {
  const box = paneBox(paneId);
  if (!box) return;
  clearDots(paneId);
  box.innerHTML = '';
  const empty = document.createElement('div');
  empty.className = 'empty-state';
  const p = document.createElement('p');
  p.textContent = paneId === 'A'
    ? '从这里快速理解项目全局，或直接点击下方快捷问题：'
    : '针对具体函数或细节追问（会自动携带总览窗格上下文）：';
  const chips = document.createElement('div');
  chips.className = 'prompt-chips';
  (PROMPT_CHIPS[paneId] || []).forEach(text => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'prompt-chip';
    chip.textContent = text;
    chip.onclick = () => {
      const inp = paneInput(paneId);
      if (inp) {
        inp.value = text;
        autoResizeTextarea(inp);
      }
      askQuestion(paneId);
    };
    chips.appendChild(chip);
  });
  empty.append(p, chips);
  box.appendChild(empty);
}

function renderConvList() {
  const list = document.getElementById('convList');
  if (!list) return;
  const kw = ((document.getElementById('convSearch') || {}).value || '').trim().toLowerCase();
  list.innerHTML = '';
  const filtered = kw
    ? conversations.filter(c => (c.title || '').toLowerCase().includes(kw) || (c.repo || '').toLowerCase().includes(kw))
    : conversations;

  if (!filtered.length) {
    const li = document.createElement('li');
    li.className = 'conv-empty';
    li.textContent = kw ? '没有匹配的对话' : '暂无历史对话';
    list.appendChild(li);
    return;
  }
  filtered.forEach(c => {
    const li = document.createElement('li');
    li.className = 'conv-item' + (anyPaneHasConv(c.id) ? ' active' : '');
    const title = document.createElement('div');
    title.className = 'conv-title';
    title.textContent = c.title || '(无标题)';
    title.title = c.title || '';
    const meta = document.createElement('div');
    meta.className = 'conv-meta';
    const repo = document.createElement('span');
    repo.className = 'mono';
    repo.textContent = c.repo;
    const del = document.createElement('span');
    del.className = 'conv-del';
    del.textContent = '删除';
    del.onclick = (ev) => { ev.stopPropagation(); deleteConversation(c.id); };
    meta.append(repo, del);
    li.append(title, meta);
    li.onclick = () => openConversation(c.id);
    list.appendChild(li);
  });
}

async function loadConversations() {
  try {
    conversations = await apiGet('/conversations');
    renderConvList();
  } catch (e) {
    console.error(e);
  }
}

function appendMessage(paneId, role, content) {
  const box = paneBox(paneId);
  const empty = box.querySelector('.empty-state');
  if (empty) empty.remove();
  const bubble = document.createElement('div');
  bubble.className = 'chat-msg ' + (role === 'user' ? 'chat-q' : 'chat-a');
  if (role === 'user') {
    bubble.textContent = content;
  } else {
    bubble.innerHTML = renderAnswer(content);
    enhanceCodeBlocks(bubble);
    linkifyFileRefs(bubble);
    renderMermaidBlocks(bubble);
  }
  box.appendChild(bubble);
  if (role === 'user') addDot(paneId, bubble);
  box.scrollTop = box.scrollHeight;
  return bubble;
}

function addFeedback(bubble, repo, question, convId, traceId) {
  const bar = document.createElement('div');
  bar.className = 'feedback-bar';

  const sendFb = async (rating, comment) => {
    await apiPost('/feedback', {
      repo: repo,
      conversation_id: convId || null,
      trace_id: traceId || null,
      question: question,
      rating: rating,
      comment: comment || null,
    });
  };

  let commentBox = null;
  const upBtn = document.createElement('button');
  upBtn.type = 'button';
  upBtn.className = 'fb-btn';
  upBtn.textContent = '👍 有帮助';
  upBtn.onclick = async () => {
    try {
      await sendFb(1, null);
      upBtn.classList.add('active');
      downBtn.classList.remove('active');
      if (commentBox) { commentBox.remove(); commentBox = null; }
      showToast('感谢反馈 👍');
    } catch (e) { console.error(e); }
  };

  const downBtn = document.createElement('button');
  downBtn.type = 'button';
  downBtn.className = 'fb-btn';
  downBtn.textContent = '👎 待改进';
  downBtn.onclick = async () => {
    try {
      await sendFb(-1, null);
      downBtn.classList.add('active');
      upBtn.classList.remove('active');
      if (commentBox) return;
      commentBox = document.createElement('div');
      commentBox.className = 'fb-comment-box';

      const tagsWrap = document.createElement('div');
      tagsWrap.className = 'fb-tags';
      const input = document.createElement('input');
      input.type = 'text';
      input.placeholder = '可选：补充一句原因（用于周报坏例复盘）';

      ['检索漏文件', '答非所问', '代码幻觉', '信息不完整'].forEach(tag => {
        const t = document.createElement('button');
        t.type = 'button';
        t.className = 'fb-tag';
        t.textContent = tag;
        t.onclick = () => { input.value = input.value ? `${input.value}；${tag}` : tag; input.focus(); };
        tagsWrap.appendChild(t);
      });

      const row = document.createElement('div');
      row.className = 'fb-comment-row';
      const submitBtn = document.createElement('button');
      submitBtn.type = 'button';
      submitBtn.className = 'btn-xs';
      submitBtn.textContent = '提交备注';
      submitBtn.onclick = async () => {
        const note = input.value.trim();
        if (!note) { commentBox.remove(); commentBox = null; return; }
        await sendFb(-1, note);
        commentBox.remove();
        commentBox = null;
        showToast('已记录差评原因');
      };
      row.append(input, submitBtn);
      commentBox.append(tagsWrap, row);
      bar.appendChild(commentBox);
    } catch (e) { console.error(e); }
  };

  bar.append(upBtn, downBtn);
  bubble.appendChild(bar);
}

async function openConversation(id) {
  const paneId = singlePane ? 'A' : focusedPane;
  try {
    const conv = await apiGet(`/conversations/${encodeURIComponent(id)}`);
    paneState[paneId].convId = conv.id;
    paneState[paneId].repo = conv.repo;
    setActiveRepo(conv.repo, { skipGraphReload: true });
    const box = paneBox(paneId);
    clearDots(paneId);
    box.innerHTML = '';
    if (!conv.messages.length) {
      renderEmptyPane(paneId);
    } else {
      conv.messages.forEach(m => appendMessage(paneId, m.role, m.content));
    }
    renderConvList();
    box.scrollTop = box.scrollHeight;
    setFocusedPane(paneId);
  } catch (e) {
    showToast('打开对话失败：' + e.message);
  }
}

function newConversationForPane(paneId) {
  if (paneState[paneId].abortCtrl) {
    paneState[paneId].abortCtrl.abort();
    paneState[paneId].abortCtrl = null;
  }
  paneState[paneId].convId = null;
  paneState[paneId].repo = null;
  renderEmptyPane(paneId);
  renderConvList();
  const inp = paneInput(paneId);
  if (inp) inp.focus();
  setFocusedPane(paneId);
}

function newConversation() { newConversationForPane(singlePane ? 'A' : focusedPane); }

async function deleteConversation(id) {
  try {
    await apiDelete(`/conversations/${encodeURIComponent(id)}`);
    PANES.forEach(p => { if (paneState[p].convId === id) newConversationForPane(p); });
    await loadConversations();
  } catch (e) {
    console.error(e);
  }
}

function setPaneSending(paneId, sending) {
  const btn = paneSendBtn(paneId);
  if (!btn) return;
  if (sending) {
    btn.textContent = '⏹ 停止';
    btn.classList.add('btn-danger');
  } else {
    btn.textContent = '发送';
    btn.classList.remove('btn-danger');
  }
}

function handleSendOrStop(paneId) {
  if (paneState[paneId].abortCtrl) {
    paneState[paneId].abortCtrl.abort();
    paneState[paneId].abortCtrl = null;
    setPaneSending(paneId, false);
    mascotState('');
    showToast('已停止生成');
    return;
  }
  askQuestion(paneId);
}

async function askQuestion(paneId) {
  paneId = paneId || (singlePane ? 'A' : focusedPane);
  if (paneState[paneId].abortCtrl) return;
  setFocusedPane(paneId);

  const repo = activeRepo;
  const input = paneInput(paneId);
  const q = (input.value || '').trim();
  if (!repo) { showToast('请先在顶部选择一个已分析仓库'); return; }
  if (!q) return;

  const box = paneBox(paneId);
  if (!paneState[paneId].convId || paneState[paneId].repo !== repo) {
    try {
      const conv = await apiPost('/conversations', { repo: repo, title: q.slice(0, 80) });
      paneState[paneId].convId = conv.id;
      paneState[paneId].repo = conv.repo;
      renderConvList();
    } catch (e) { /* proceed without history if creation fails */ }
  }

  appendMessage(paneId, 'user', q);
  input.value = '';
  autoResizeTextarea(input);

  const pending = document.createElement('div');
  pending.className = 'chat-msg chat-a';
  pending.style.color = 'var(--muted)';
  pending.textContent = '检索代码并生成中...';
  box.appendChild(pending);
  box.scrollTop = box.scrollHeight;

  const abortCtrl = new AbortController();
  paneState[paneId].abortCtrl = abortCtrl;
  setPaneSending(paneId, true);
  mascotState('thinking');

  const body = { question: q, conversation_id: paneState[paneId].convId };
  if (paneId === 'B' && paneState.A.convId) {
    body.context_conversation_id = paneState.A.convId;
  }

  let fullText = '';
  let traceId = null;
  let finalConvId = paneState[paneId].convId;
  let bubble = null;

  try {
    const resp = await fetch(API + `/repos/${encodeURIComponent(repo)}/query/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: abortCtrl.signal,
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || resp.statusText);
    }
    bubble = document.createElement('div');
    bubble.className = 'chat-msg chat-a';
    pending.replaceWith(bubble);

    const ct = resp.headers.get('content-type') || '';
    if (resp.body && ct.includes('text/event-stream')) {
      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split('\n\n');
        buf = parts.pop() || '';
        for (const part of parts) {
          const line = part.split('\n').find(l => l.startsWith('data: '));
          if (!line) continue;
          try {
            const ev = JSON.parse(line.slice(6));
            if (ev.type === 'chunk' && ev.content) {
              fullText += ev.content;
              bubble.innerHTML = renderAnswer(fullText);
              box.scrollTop = box.scrollHeight;
            } else if (ev.type === 'done') {
              traceId = ev.trace_id || null;
              if (ev.conversation_id) finalConvId = ev.conversation_id;
            } else if (ev.type === 'error') {
              throw new Error(ev.detail || '流式输出异常');
            }
          } catch (parseErr) {
            if (parseErr instanceof SyntaxError) continue;
            throw parseErr;
          }
        }
      }
    } else {
      const data = await resp.json();
      fullText = data.answer || '';
      traceId = data.trace_id || null;
      if (data.conversation_id) finalConvId = data.conversation_id;
    }

    bubble.innerHTML = renderAnswer(fullText);
    enhanceCodeBlocks(bubble);
    linkifyFileRefs(bubble);
    await renderMermaidBlocks(bubble);
    addFeedback(bubble, repo, q, finalConvId, traceId);
    loadConversations();
    mascotState('happy');
  } catch (e) {
    if (e.name === 'AbortError') {
      if (bubble && fullText) {
        bubble.innerHTML = renderAnswer(fullText + '\n\n*（已手动停止生成）*');
        enhanceCodeBlocks(bubble);
        linkifyFileRefs(bubble);
      } else if (pending.parentNode) {
        pending.textContent = '（已取消）';
      }
    } else {
      mascotState('');
      const target = bubble || pending;
      target.style.color = 'var(--danger)';
      target.textContent = '错误：' + e.message;
    }
  } finally {
    paneState[paneId].abortCtrl = null;
    setPaneSending(paneId, false);
    box.scrollTop = box.scrollHeight;
  }
}

function toggleSidebar() {
  const sb = document.getElementById('qaSidebar');
  const hidden = sb.classList.toggle('hidden');
  document.getElementById('sidebarToggle').textContent = hidden ? '显示边栏' : '隐藏边栏';
  try { localStorage.setItem('cba.sidebarHidden', hidden ? '1' : '0'); } catch (e) {}
}

function togglePaneLayout() {
  singlePane = !singlePane;
  const panes = document.getElementById('qaPanes');
  panes.classList.toggle('single-pane', singlePane);
  document.getElementById('layoutToggle').textContent = singlePane ? '双栏对比' : '单栏专注';
  if (singlePane) setFocusedPane('A');
  try { localStorage.setItem('cba.singlePane', singlePane ? '1' : '0'); } catch (e) {}
}

function initPaneResizer() {
  const resizer = document.getElementById('paneResizer');
  const panes = document.getElementById('qaPanes');
  const paneA = paneEl('A');
  const paneB = paneEl('B');
  if (!resizer || !panes || !paneA || !paneB) return;

  let dragging = false;
  resizer.addEventListener('mousedown', (e) => {
    dragging = true;
    resizer.classList.add('dragging');
    e.preventDefault();
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    const rect = panes.getBoundingClientRect();
    const pct = Math.max(25, Math.min(75, ((e.clientX - rect.left) / rect.width) * 100));
    paneA.style.flex = `0 0 ${pct.toFixed(1)}%`;
    paneB.style.flex = `1 1 ${(100 - pct).toFixed(1)}%`;
  });
  window.addEventListener('mouseup', () => {
    if (!dragging) return;
    dragging = false;
    resizer.classList.remove('dragging');
  });
}

// ===== Tab 3: PR Dashboard =====
function savePrToken(val) {
  try { sessionStorage.setItem('cba.prToken', val || ''); } catch (e) {}
}

function riskBadgeHtml(score) {
  const map = {
    high: ['badge-danger', '高风险'],
    medium: ['badge-warn', '中风险'],
    low: ['badge-ok', '低风险'],
    none: ['badge', '无函数改动'],
  };
  const [cls, label] = map[score] || ['badge', escapeHtml(score || '未知')];
  return `<span class="badge ${cls}">${label}</span>`;
}

function statusBadgeHtml(st) {
  const map = {
    added: ['badge-ok', '新增'],
    modified: ['badge-primary', '修改'],
    deleted: ['badge-danger', '删除'],
    renamed: ['badge-warn', '重命名'],
  };
  const [cls, label] = map[st] || ['badge', escapeHtml(st || '-')];
  return `<span class="badge ${cls}">${label}</span>`;
}

async function analyzePR() {
  const btn = document.getElementById('prBtn');
  const result = document.getElementById('prResult');
  const url = (document.getElementById('prUrl').value || '').trim();
  const token = (document.getElementById('prToken').value || '').trim();
  if (!url) return;

  btn.disabled = true;
  btn.textContent = '分析中...';
  result.innerHTML = '<div style="margin-top:12px"><span class="badge badge-primary">正在拉取 PR Diff 并在独立 worktree 中做 AST 影响分析...</span></div>';

  try {
    const payload = { pr_url: url };
    if (token) payload.github_token = token;
    const data = await apiPost('/analysis/pr', payload);
    const repoShort = (data.repo || '').split('/').pop() || '';

    result.innerHTML = '';
    const dash = document.createElement('div');
    dash.className = 'pr-dashboard';

    // Header bar
    const head = document.createElement('div');
    head.className = 'pr-header-bar';
    head.innerHTML = `
      <div>
        <div class="pr-title">PR #${Number(data.pr_number)}：${escapeHtml(data.title)}</div>
        <div class="pr-branches">${escapeHtml(data.repo)} &nbsp;|&nbsp; ${escapeHtml(data.base_branch)} ← ${escapeHtml(data.head_branch)}</div>
      </div>
      <div>${riskBadgeHtml(data.risk_score)}</div>
    `;
    dash.appendChild(head);

    // 4 KPI cards
    const stats = data.stats || {};
    const kpis = document.createElement('div');
    kpis.className = 'kpi-grid';
    kpis.innerHTML = `
      <div class="kpi-card"><div class="kpi-label">变更文件</div><div class="kpi-value">${Number(stats.files_changed || 0)}</div></div>
      <div class="kpi-card"><div class="kpi-label">代码增删</div><div class="kpi-value"><span class="add-num">+${Number(stats.additions || 0)}</span> / <span class="del-num">-${Number(stats.deletions || 0)}</span></div></div>
      <div class="kpi-card"><div class="kpi-label">受影响函数</div><div class="kpi-value">${Number(stats.functions_affected || 0)}</div></div>
      <div class="kpi-card"><div class="kpi-label">下游调用点</div><div class="kpi-value">${Object.values(data.impacted_callers || {}).reduce((a, b) => a + (b ? b.length : 0), 0)}</div></div>
    `;
    dash.appendChild(kpis);

    // AI summary box
    const sumBox = document.createElement('div');
    sumBox.className = 'pr-summary-box';
    const sumTitle = document.createElement('h3');
    sumTitle.textContent = '✨ AI 代码级评审总结';
    const sumBody = document.createElement('div');
    sumBody.className = 'chat-a';
    sumBody.style.cssText = 'background:transparent;border:none;padding:0';
    sumBody.innerHTML = renderAnswer(data.summary || '（未生成 AI 总结，可能是模型不可用）');
    sumBox.append(sumTitle, sumBody);
    dash.appendChild(sumBox);

    // Changed files table
    const filesCard = document.createElement('div');
    filesCard.className = 'card';
    filesCard.innerHTML = '<div class="card-head"><h2>变更文件明细</h2></div>';
    const fTable = document.createElement('table');
    fTable.className = 'data-table';
    fTable.innerHTML = '<thead><tr><th>文件</th><th>状态</th><th>增删</th><th>触及函数</th></tr></thead><tbody></tbody>';
    const fTbody = fTable.querySelector('tbody');
    (data.files || []).forEach(fb => {
      const tr = document.createElement('tr');
      const tdFile = document.createElement('td');
      const fLink = document.createElement('code');
      fLink.className = 'file-link mono';
      fLink.textContent = fb.file;
      fLink.title = '点击查看该文件源码';
      fLink.onclick = () => openViewer(fb.file, 1, 0, repoShort || activeRepo);
      tdFile.appendChild(fLink);

      const tdSt = document.createElement('td');
      tdSt.innerHTML = statusBadgeHtml(fb.status);

      const tdDiff = document.createElement('td');
      tdDiff.className = 'mono';
      tdDiff.innerHTML = `<span class="add-num">+${Number(fb.additions || 0)}</span> / <span class="del-num">-${Number(fb.deletions || 0)}</span>`;

      const tdFn = document.createElement('td');
      const funcs = fb.affected_functions || [];
      tdFn.textContent = funcs.length ? funcs.join('、') : '—';
      tr.append(tdFile, tdSt, tdDiff, tdFn);
      fTbody.appendChild(tr);
    });
    filesCard.appendChild(fTable);
    dash.appendChild(filesCard);

    // Impacted callers
    const callerEntries = Object.entries(data.impacted_callers || {}).filter(([, cs]) => cs && cs.length);
    if (callerEntries.length) {
      const cCard = document.createElement('div');
      cCard.className = 'card';
      cCard.innerHTML = '<div class="card-head"><h2>受影响的下游调用者</h2></div>';
      const ul = document.createElement('ul');
      ul.style.cssText = 'list-style:none;display:flex;flex-direction:column;gap:6px';
      callerEntries.forEach(([fn, cs]) => {
        const li = document.createElement('li');
        li.style.fontSize = '13px';
        li.innerHTML = `<span class="badge badge-warn mono">${escapeHtml(fn)}</span> &nbsp;←&nbsp; <span class="mono">${cs.map(escapeHtml).join('、')}</span>`;
        ul.appendChild(li);
      });
      cCard.appendChild(ul);
      dash.appendChild(cCard);
    }

    // Raw Markdown collapsible + copy button
    const mdDet = document.createElement('details');
    mdDet.className = 'card';
    const mdSum = document.createElement('summary');
    mdSum.style.cssText = 'cursor:pointer;font-weight:600;font-size:13px;display:flex;justify-content:space-between;align-items:center';
    const sumLabel = document.createElement('span');
    sumLabel.textContent = '查看完整 Markdown 评审报告';
    const copyMdBtn = document.createElement('button');
    copyMdBtn.type = 'button';
    copyMdBtn.className = 'btn-ghost btn-xs';
    copyMdBtn.textContent = '复制 Markdown';
    copyMdBtn.onclick = (ev) => { ev.preventDefault(); copyText(data.markdown_report || '', '已复制 Markdown 报告'); };
    mdSum.append(sumLabel, copyMdBtn);
    const mdBox = document.createElement('div');
    mdBox.className = 'chat-a';
    mdBox.style.cssText = 'margin-top:10px;border:none;background:transparent;padding:0';
    mdBox.innerHTML = renderAnswer(data.markdown_report || '');
    mdDet.append(mdSum, mdBox);
    dash.appendChild(mdDet);

    result.appendChild(dash);
  } catch (e) {
    result.innerHTML = '';
    const err = document.createElement('div');
    err.style.marginTop = '12px';
    const badge = document.createElement('span');
    badge.className = 'badge badge-danger';
    badge.textContent = '❌ ' + e.message;
    err.appendChild(badge);
    result.appendChild(err);
  } finally {
    btn.disabled = false;
    btn.textContent = '分析 PR';
  }
}

// ===== Tab 4: Dependency Graph =====
function graphPalette() {
  if (currentTheme === 'light') {
    return {
      fileColor: { background: '#eff6ff', border: '#2563eb', highlight: { background: '#dbeafe', border: '#1d4ed8' } },
      funcColor: { background: '#f8fafc', border: '#64748b', highlight: { background: '#e2e8f0', border: '#0969da' } },
      focusColor: { background: '#dcfce7', border: '#16a34a', highlight: { background: '#bbf7d0', border: '#15803d' } },
      fileFont: { color: '#1e3a8a', size: 13 },
      funcFont: { color: '#1f2328' },
      focusFont: { color: '#14532d' },
      edgeColor: { color: '#94a3b8', highlight: '#0969da' },
      edgeDim: { color: '#cbd5e1', opacity: 0.25 },
      edgeFont: { color: '#0969da', size: 12, background: '#f6f8fa', strokeWidth: 0 },
    };
  }
  if (currentTheme === 'dopamine') {
    return {
      fileColor: { background: '#2a2340', border: '#ffd93d', highlight: { background: '#3a3055', border: '#ffd93d' } },
      funcColor: { background: '#241b3d', border: '#a78bfa', highlight: { background: '#332556', border: '#c4b5fd' } },
      focusColor: { background: '#0f3b33', border: '#4ade80', highlight: { background: '#155e4f', border: '#4ade80' } },
      fileFont: { color: '#ffe680', size: 13 },
      funcFont: { color: '#d9ccff' },
      focusFont: { color: '#9cf7e0' },
      edgeColor: { color: '#5b4f80', highlight: '#ff5fa2' },
      edgeDim: { color: '#2a2440', opacity: 0.15 },
      edgeFont: { color: '#ffd93d', size: 12, background: '#0c0a16', strokeWidth: 0 },
    };
  }
  // dark (default)
  return {
    fileColor: { background: '#172536', border: '#38bdf8', highlight: { background: '#1e334a', border: '#7dd3fc' } },
    funcColor: { background: '#1c222b', border: '#475569', highlight: { background: '#263040', border: '#818cf8' } },
    focusColor: { background: '#132f22', border: '#3fb950', highlight: { background: '#1a4230', border: '#56d364' } },
    fileFont: { color: '#bae6fd', size: 13 },
    funcFont: { color: '#e6edf3' },
    focusFont: { color: '#a7f3d0' },
    edgeColor: { color: '#475569', highlight: '#38bdf8' },
    edgeDim: { color: '#262f3b', opacity: 0.2 },
    edgeFont: { color: '#7dd3fc', size: 12, background: '#0b0f14', strokeWidth: 0 },
  };
}

function getVisOptions() {
  const pal = graphPalette();
  return {
    autoResize: true,
    physics: {
      stabilization: { iterations: 220 },
      barnesHut: { gravitationalConstant: -9000, springLength: 130, springConstant: 0.035 },
    },
    nodes: { shape: 'box', margin: 8, font: { size: 13 }, borderWidth: 1.5 },
    edges: {
      arrows: 'to',
      color: pal.edgeColor,
      font: pal.edgeFont,
      smooth: { type: 'continuous' },
    },
    interaction: { hover: true, navigationButtons: true, zoomView: true, dragView: true, tooltipDelay: 120 },
  };
}

function setGraphMode(mode) {
  graphMode = mode;
  document.querySelectorAll('.view-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  if (graphCache) renderCurrentGraph();
}

function setInspector(infoText, actions = []) {
  const info = document.getElementById('edgeInfo');
  const act = document.getElementById('inspectorActions');
  if (info) info.textContent = infoText;
  if (!act) return;
  act.innerHTML = '';
  actions.forEach(({ label, primary, onClick }) => {
    const b = document.createElement('button');
    b.className = (primary ? '' : 'btn-ghost ') + 'btn-xs';
    b.textContent = label;
    b.onclick = onClick;
    act.appendChild(b);
  });
}

function inspectNode(nodeId) {
  let kind = 'func';
  let key = nodeId;
  if (nodeId.startsWith('F:')) { kind = 'file'; key = nodeId.slice(2); }
  else if (nodeId.startsWith('N:')) { kind = 'func'; key = nodeId.slice(2); }
  else if (funcsByFile.has(nodeId)) { kind = 'file'; }

  if (kind === 'file') {
    const count = (funcsByFile.get(key) || []).length;
    setInspector(`文件：${key}（包含 ${count} 个已解析节点）`, [
      { label: '查看源码', primary: true, onClick: () => openViewer(key, 1, 0, activeRepo) },
      {
        label: '在问答中询问',
        onClick: () => {
          switchTab('qa');
          const p = singlePane ? 'A' : 'B';
          const inp = paneInput(p);
          if (inp) { inp.value = `请讲解 ${key} 这个文件的主要职责和核心实现`; autoResizeTextarea(inp); inp.focus(); }
        },
      },
    ]);
    return;
  }

  const n = nodeById.get(key);
  if (!n) return;
  const desc = n.desc ? ` — ${n.desc}` : '';
  setInspector(`函数：${n.id}（${n.file}，入度 ${n.in} / 出度 ${n.out}）${desc}`, [
    { label: '查看源码', primary: true, onClick: () => openViewer(n.file, 1, 0, activeRepo) },
    {
      label: '在问答中提问',
      onClick: () => {
        switchTab('qa');
        const p = singlePane ? 'A' : 'B';
        const inp = paneInput(p);
        if (inp) { inp.value = `请详细解释 ${n.file} 中 ${n.id} 的实现和上下游调用关系`; autoResizeTextarea(inp); inp.focus(); }
      },
    },
  ]);
}

function restoreEdges() {
  if (!edgesDS) return;
  edgesDS.getIds().forEach(id => {
    const e = edgesDS.get(id);
    if (!e) return;
    edgesDS.update({ id: id, label: e.baseLabel, color: e.baseColor, width: e.baseWidth, font: e.baseFont });
  });
}

function buildEdgeObjects(edges) {
  const pal = graphPalette();
  return edges.map(e => {
    const id = (e.id !== undefined) ? e.id : (e.from + '>' + e.to);
    const color = e.color || pal.edgeColor;
    const font = e.font || pal.edgeFont;
    const obj = {
      id: id, from: e.from, to: e.to,
      label: e.label || '', rel: e.rel || '',
      dashes: !!e.dashes, width: e.width || 1,
      color: color, baseColor: color, baseLabel: e.label || '',
      baseWidth: e.width || 1, font: font, baseFont: font,
    };
    if (e.arrows !== undefined) obj.arrows = e.arrows;
    return obj;
  });
}

function nodeSig(n) {
  return [n.label, n.title || '', n.shape || '', JSON.stringify(n.color || ''), JSON.stringify(n.font || '')].join('\u0001');
}

function edgeSig(e) {
  return [e.from, e.to, e.label || '', e.rel || '', e.dashes ? 1 : 0, e.width || 1, JSON.stringify(e.color || '')].join('\u0001');
}

function syncDataSet(ds, items, sigFn) {
  const wanted = new Set(items.map(i => i.id));
  const stale = ds.getIds().filter(id => !wanted.has(id));
  if (stale.length) ds.remove(stale);
  const updates = [];
  for (const item of items) {
    const cur = ds.get(item.id);
    if (!cur || sigFn(cur) !== sigFn(item)) updates.push(item);
  }
  if (updates.length) ds.update(updates);
}

function bindNetworkHandlers() {
  graphNetwork.on('selectEdge', (params) => {
    restoreEdges();
    const id = params.edges[0];
    if (id === undefined) return;
    const sel = edgesDS.get(id);
    if (!sel) return;
    const pal = graphPalette();
    edgesDS.getIds().forEach(eid => {
      if (eid === id) {
        edgesDS.update({
          id: eid, label: sel.rel || '关联', width: 3.5,
          color: { color: pal.edgeColor.highlight, highlight: pal.edgeColor.highlight },
          font: pal.edgeFont,
        });
      } else {
        edgesDS.update({ id: eid, color: pal.edgeDim, width: 1 });
      }
    });
    setInspector(sel.rel || '');
  });
  graphNetwork.on('deselectEdge', () => {
    restoreEdges();
  });
  graphNetwork.on('click', (params) => {
    if (params.nodes.length) {
      const nid = params.nodes[0];
      inspectNode(nid);
      if (graphNetwork.__onNodeClick) graphNetwork.__onNodeClick(nid);
    }
  });
}

function drawNetwork(nodes, edges, onNodeClick) {
  document.getElementById('graphTree').style.display = 'none';
  document.getElementById('crumbBar').style.display = (graphMode === 'drill') ? 'flex' : 'none';
  const container = document.getElementById('graphNetwork');
  container.style.display = 'block';
  if (!window.vis || !window.vis.Network) {
    if (graphNetwork) { graphNetwork.destroy(); graphNetwork = null; }
    nodesDS = edgesDS = networkContainer = null;
    container.innerHTML = '<div style="padding:16px;color:var(--danger)">vis-network 未加载（vendor 文件缺失）</div>';
    return;
  }
  if (!graphNetwork || networkContainer !== container) {
    if (graphNetwork) graphNetwork.destroy();
    container.innerHTML = '';
    nodesDS = new vis.DataSet();
    edgesDS = new vis.DataSet();
    networkContainer = container;
    graphNetwork = new vis.Network(container, { nodes: nodesDS, edges: edgesDS }, getVisOptions());
    bindNetworkHandlers();
  }
  graphNetwork.__onNodeClick = onNodeClick || null;
  syncDataSet(nodesDS, nodes, nodeSig);
  syncDataSet(edgesDS, buildEdgeObjects(edges), edgeSig);
}

function searchGraphNode() {
  const kw = (document.getElementById('graphSearch').value || '').trim().toLowerCase();
  if (!kw || !graphCache) return;
  if (graphMode === 'tree') {
    const matches = [...document.querySelectorAll('#graphTree summary, #graphTree .tree-leaf')]
      .filter(el => el.textContent.toLowerCase().includes(kw));
    if (matches.length) {
      let cur = matches[0].parentElement;
      while (cur && cur.id !== 'graphTree') {
        if (cur.tagName === 'DETAILS') cur.open = true;
        cur = cur.parentElement;
      }
      matches[0].scrollIntoView({ block: 'center', behavior: 'smooth' });
      showToast(`已定位到 ${matches[0].textContent.trim().slice(0, 40)}`);
    } else {
      showToast('调用树中未找到匹配项');
    }
    return;
  }
  if (!nodesDS || !graphNetwork) return;
  const hit = nodesDS.get().find(n =>
    (n.label || '').toLowerCase().includes(kw) || (n.title || '').toLowerCase().includes(kw)
  );
  if (hit) {
    graphNetwork.selectNodes([hit.id]);
    graphNetwork.focus(hit.id, { scale: 1.25, animation: { duration: 400 } });
    inspectNode(hit.id);
    showToast(`已定位：${hit.label}`);
    return;
  }
  // If in drill mode and function isn't expanded yet, expand it automatically!
  if (graphMode === 'drill') {
    const fnHit = [...nodeById.keys()].find(id => id.toLowerCase().includes(kw));
    if (fnHit) {
      expandFunc(fnHit);
      setTimeout(() => {
        if (graphNetwork && nodesDS.get('N:' + fnHit)) {
          graphNetwork.selectNodes(['N:' + fnHit]);
          graphNetwork.focus('N:' + fnHit, { scale: 1.2, animation: { duration: 400 } });
          inspectNode('N:' + fnHit);
        }
      }, 250);
      showToast(`已展开并定位函数：${fnHit}`);
      return;
    }
  }
  showToast('未找到匹配的节点');
}

function buildIndexes() {
  nodeById = new Map();
  funcsByFile = new Map();
  callersOf = new Map();
  calleesOf = new Map();
  (graphCache.nodes || []).forEach(n => {
    nodeById.set(n.id, n);
    if (!funcsByFile.has(n.file)) funcsByFile.set(n.file, []);
    funcsByFile.get(n.file).push(n.id);
    callersOf.set(n.id, new Set());
    calleesOf.set(n.id, new Set());
  });
  (graphCache.edges || []).forEach(e => {
    if (callersOf.has(e.target)) callersOf.get(e.target).add(e.source);
    if (calleesOf.has(e.source)) calleesOf.get(e.source).add(e.target);
  });
  allFiles = [...funcsByFile.keys()].sort();
  fileEdgeList = graphCache.file_edges || [];
}

function fileLabel(path) { return path.split(/[\\/]/).pop(); }
function funcDesc(name) { const n = nodeById.get(name); return (n && n.desc) ? n.desc : ''; }
function callRel(source, target) {
  const d = funcDesc(target);
  return d ? (`调用 ${target}：${d}`) : (`${source} 调用 ${target}`);
}

function renderCrumbs() {
  const bar = document.getElementById('crumbBar');
  bar.innerHTML = '';
  drillStack.forEach((step, i) => {
    if (i > 0) {
      const sep = document.createElement('span');
      sep.className = 'crumb-sep';
      sep.textContent = '›';
      bar.appendChild(sep);
    }
    const c = document.createElement('span');
    c.className = 'crumb' + (i === drillStack.length - 1 ? ' current' : '');
    c.textContent = step.kind === 'root' ? '全部文件' : (step.kind === 'file' ? fileLabel(step.file) : step.name);
    if (step.kind === 'file') c.title = step.file;
    c.onclick = () => { drillStack = drillStack.slice(0, i + 1); renderDrill(); };
    bar.appendChild(c);
  });
  if (drillStack.length > 1) {
    const back = document.createElement('button');
    back.className = 'btn-ghost btn-xs';
    back.textContent = '← 返回';
    back.onclick = () => { drillStack = drillStack.slice(0, -1); renderDrill(); };
    bar.appendChild(back);
  }
}

function expandFile(file) { drillStack.push({ kind: 'file', file: file }); renderDrill(); }
function expandFunc(name) { drillStack.push({ kind: 'func', name: name }); renderDrill(); }

function renderDrill() {
  const pal = graphPalette();
  const hint = document.getElementById('graphHint');
  const expandedFiles = new Set();
  const expandedFuncs = new Set();
  const last = drillStack[drillStack.length - 1];
  drillStack.forEach(step => {
    if (step.kind === 'file') expandedFiles.add(step.file);
    else if (step.kind === 'func') {
      expandedFuncs.add(step.name);
      (callersOf.get(step.name) || []).forEach(c => expandedFuncs.add(c));
      (calleesOf.get(step.name) || []).forEach(c => expandedFuncs.add(c));
    }
  });
  const visibleFuncs = new Set();
  expandedFiles.forEach(f => (funcsByFile.get(f) || []).forEach(fn => visibleFuncs.add(fn)));
  expandedFuncs.forEach(fn => { if (nodeById.has(fn)) visibleFuncs.add(fn); });

  const nodes = allFiles.map(f => ({
    id: 'F:' + f, label: fileLabel(f), title: f, shape: 'hexagon',
    color: pal.fileColor, font: pal.fileFont,
  }));
  visibleFuncs.forEach(fn => {
    const n = nodeById.get(fn);
    const focal = last.kind === 'func' && last.name === fn;
    nodes.push({
      id: 'N:' + fn, label: fn, title: fn + '\n' + (n ? n.file : ''),
      shape: 'box', color: focal ? pal.focusColor : pal.funcColor,
      font: focal ? pal.focusFont : pal.funcFont,
    });
  });

  const edges = [];
  expandedFiles.forEach(f => (funcsByFile.get(f) || []).forEach(fn => {
    if (!visibleFuncs.has(fn)) return;
    edges.push({ from: 'F:' + f, to: 'N:' + fn, dashes: true, arrows: '', color: pal.edgeDim, rel: fn + ' 属于 ' + fileLabel(f) });
  }));
  fileEdgeList.forEach(e => {
    edges.push({
      from: 'F:' + e.source, to: 'F:' + e.target, label: '',
      rel: fileLabel(e.source) + ' 中的函数依赖 ' + fileLabel(e.target) + ' 中的函数',
      width: 1 + Math.min(5, e.count),
    });
  });
  (graphCache.edges || []).forEach(e => {
    if (visibleFuncs.has(e.source) && visibleFuncs.has(e.target)) {
      edges.push({ from: 'N:' + e.source, to: 'N:' + e.target, label: '', rel: callRel(e.source, e.target) });
    }
  });

  hint.textContent = '最外层为文件，点击文件展开函数，点击函数展开上下游；底部可一键跳转源码或提问';
  renderCrumbs();
  drawNetwork(nodes, edges, (id) => {
    if (id.indexOf('F:') === 0) expandFile(id.slice(2));
    else if (id.indexOf('N:') === 0) expandFunc(id.slice(2));
  });
}

function renderInteractive() {
  const pal = graphPalette();
  document.getElementById('graphHint').textContent =
    (graphCache.truncated ? '⚠ 关系过多已截取部分；' : '') + '滚轮缩放、拖动平移、点击节点看源码或点击边看关系';
  drawNetwork(
    graphCache.nodes.map(n => ({
      id: n.id, label: n.id, shape: 'box', color: pal.funcColor, font: pal.funcFont,
      title: `${n.id}\n${n.file}\n入度 ${n.in} / 出度 ${n.out}`,
    })),
    graphCache.edges.map(e => ({ from: e.source, to: e.target, label: '', rel: callRel(e.source, e.target) }))
  );
}

function renderModules() {
  const pal = graphPalette();
  const fe = graphCache.file_edges || [];
  const ids = new Set();
  fe.forEach(e => { ids.add(e.source); ids.add(e.target); });
  document.getElementById('graphHint').textContent = `${ids.size} 个文件、${fe.length} 条文件间依赖`;
  drawNetwork(
    [...ids].map(f => ({ id: f, label: fileLabel(f), title: f, shape: 'hexagon', color: pal.fileColor, font: pal.fileFont })),
    fe.map(e => ({ from: e.source, to: e.target, label: '', rel: fileLabel(e.source) + ' 依赖 ' + fileLabel(e.target) }))
  );
}

function treeNode(name, graph, ancestors) {
  const callees = [...new Set(graph[name] || [])].filter(c => c !== name);
  const box = document.createElement('div');
  box.className = 'tree-node';
  if (!callees.length) {
    const leaf = document.createElement('div');
    leaf.className = 'tree-leaf';
    leaf.textContent = name;
    leaf.style.cursor = 'pointer';
    leaf.onclick = () => inspectNode(name);
    box.appendChild(leaf);
    return box;
  }
  const det = document.createElement('details');
  const sum = document.createElement('summary');
  sum.textContent = name + '  →  ' + callees.length;
  sum.onclick = () => inspectNode(name);
  det.appendChild(sum);
  if (ancestors.has(name)) {
    const cyc = document.createElement('div');
    cyc.className = 'tree-leaf';
    cyc.textContent = '(循环引用)';
    det.appendChild(cyc);
  } else {
    const next = new Set(ancestors);
    next.add(name);
    const wrap = document.createElement('div');
    wrap.className = 'tree-children';
    callees.forEach(c => wrap.appendChild(treeNode(c, graph, next)));
    det.appendChild(wrap);
  }
  box.appendChild(det);
  return box;
}

function renderTree() {
  document.getElementById('graphNetwork').style.display = 'none';
  document.getElementById('crumbBar').style.display = 'none';
  const tree = document.getElementById('graphTree');
  tree.style.display = 'block';
  tree.innerHTML = '';
  const graph = graphCache.graph || {};
  const callers = {};
  Object.keys(graph).forEach(c => (graph[c] || []).forEach(x => { (callers[x] = callers[x] || new Set()).add(c); }));
  const all = Object.keys(graph).sort();
  const roots = all.filter(n => !(callers[n] && callers[n].size));
  const reachable = new Set();
  const walk = n => { if (reachable.has(n)) return; reachable.add(n); (graph[n] || []).forEach(walk); };
  roots.forEach(walk);
  const frag = document.createDocumentFragment();
  roots.forEach(r => frag.appendChild(treeNode(r, graph, new Set())));
  const leftover = all.filter(n => !reachable.has(n));
  if (leftover.length) {
    const det = document.createElement('details');
    const sum = document.createElement('summary');
    sum.textContent = '其它（循环 / 无入口） ' + leftover.length;
    det.appendChild(sum);
    const wrap = document.createElement('div');
    wrap.className = 'tree-children';
    leftover.forEach(n => wrap.appendChild(treeNode(n, graph, new Set())));
    det.appendChild(wrap);
    frag.appendChild(det);
  }
  tree.appendChild(frag);
  document.getElementById('graphHint').textContent = `${all.length} 个函数，点击展开或定位`;
}

function renderCurrentGraph() {
  if (graphMode === 'interactive') renderInteractive();
  else if (graphMode === 'modules') renderModules();
  else if (graphMode === 'tree') renderTree();
  else renderDrill();
}

async function loadGraph() {
  const hint = document.getElementById('graphHint');
  if (!activeRepo) {
    hint.textContent = '请先在顶部选择一个已分析仓库';
    return;
  }
  hint.textContent = '加载依赖图中...';
  document.getElementById('crumbBar').style.display = 'none';
  try {
    graphCache = await apiGet(`/repos/${encodeURIComponent(activeRepo)}/graph`);
    graphCache._repo = activeRepo;
    if (!Array.isArray(graphCache.nodes) || !Array.isArray(graphCache.edges)) {
      graphCache = null;
      hint.textContent = '后端返回的是旧版接口数据，请重启后端服务后刷新';
      return;
    }
    drillStack = [{ kind: 'root' }];
    buildIndexes();
    renderCurrentGraph();
  } catch (e) {
    hint.textContent = '加载失败：' + e.message;
  }
}

// ===== Mascot =====
function mascotState(state) {
  const m = document.getElementById('mascot');
  if (!m) return;
  m.classList.remove('thinking', 'happy');
  if (state === 'thinking') m.classList.add('thinking');
  else if (state === 'happy') {
    m.classList.add('happy');
    setTimeout(() => m.classList.remove('happy'), 600);
  }
}

function toggleMascot(show) {
  const m = document.getElementById('mascot');
  const restoreBtn = document.getElementById('mascotRestoreBtn');
  if (!m) return;
  m.classList.toggle('hidden', !show);
  if (restoreBtn) restoreBtn.style.display = show ? 'none' : 'inline-flex';
  try { localStorage.setItem('cba.mascotHidden', show ? '0' : '1'); } catch (e) {}
}

function initMascot() {
  const m = document.getElementById('mascot');
  if (!m) return;
  try {
    if (localStorage.getItem('cba.mascotHidden') === '1') {
      toggleMascot(false);
    }
    const saved = JSON.parse(localStorage.getItem('cba.mascotPos') || 'null');
    if (saved && typeof saved.left === 'number') {
      m.style.left = saved.left + 'px';
      m.style.top = saved.top + 'px';
      m.style.right = 'auto';
      m.style.bottom = 'auto';
    }
  } catch (e) {}

  let dragging = false, moved = false, offX = 0, offY = 0;
  m.addEventListener('mousedown', (e) => {
    if (e.target.closest('.mascot-close')) return;
    dragging = true; moved = false;
    m.classList.add('dragging');
    const rect = m.getBoundingClientRect();
    if (m.style.right !== 'auto') {
      m.style.left = rect.left + 'px'; m.style.top = rect.top + 'px';
      m.style.right = 'auto'; m.style.bottom = 'auto';
    }
    offX = e.clientX - rect.left; offY = e.clientY - rect.top;
    e.preventDefault();
  });
  window.addEventListener('mousemove', (e) => {
    if (m.classList.contains('hidden')) return;
    if (dragging) {
      moved = true;
      m.style.left = Math.max(0, Math.min(window.innerWidth - m.offsetWidth, e.clientX - offX)) + 'px';
      m.style.top = Math.max(0, Math.min(window.innerHeight - m.offsetHeight, e.clientY - offY)) + 'px';
      return;
    }
    const rect = m.getBoundingClientRect();
    const dx = (e.clientX - (rect.left + rect.width / 2)) / window.innerWidth;
    const dy = (e.clientY - (rect.top + rect.height / 2)) / window.innerHeight;
    m.style.setProperty('--mx', (dx * 12).toFixed(1) + 'px');
    m.style.setProperty('--my', (dy * 12).toFixed(1) + 'px');
  });
  window.addEventListener('mouseup', () => {
    if (!dragging) return;
    dragging = false;
    m.classList.remove('dragging');
    if (moved) {
      try {
        localStorage.setItem('cba.mascotPos', JSON.stringify({
          left: parseInt(m.style.left, 10), top: parseInt(m.style.top, 10),
        }));
      } catch (e) {}
    }
  });
}

// ===== Bootstrap =====
function initWorkspace() {
  const savedTheme = (() => { try { return localStorage.getItem('cba.theme') || 'dark'; } catch (e) { return 'dark'; } })();
  setTheme(savedTheme);

  PANES.forEach(p => {
    renderEmptyPane(p);
    const el = paneEl(p);
    if (el) el.addEventListener('mousedown', () => setFocusedPane(p));
    const inp = paneInput(p);
    if (inp) {
      inp.addEventListener('focus', () => setFocusedPane(p));
      inp.addEventListener('input', () => autoResizeTextarea(inp));
      inp.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
          e.preventDefault();
          askQuestion(p);
        }
      });
    }
  });

  const qaPanesEl = document.getElementById('qaPanes');
  if (qaPanesEl) {
    qaPanesEl.addEventListener('click', (e) => {
      const el = e.target.closest('code.file-link');
      if (el) openViewer(el.dataset.path, el.dataset.start, el.dataset.end);
    });
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeViewer();
      closeMetrics();
      closeDiagram();
    }
  });

  try {
    if (localStorage.getItem('cba.sidebarHidden') === '1') toggleSidebar();
    if (localStorage.getItem('cba.singlePane') === '1') togglePaneLayout();
    const savedTok = sessionStorage.getItem('cba.prToken');
    if (savedTok && document.getElementById('prToken')) document.getElementById('prToken').value = savedTok;
  } catch (e) {}

  initPaneResizer();
  initDiagramViewer();
  initMascot();

  loadConversations();
  loadRepos();
  if (location.hash) switchTab(location.hash.slice(1));
  const convParam = new URLSearchParams(location.search).get('conv');
  if (convParam) {
    switchTab('qa');
    openConversation(convParam);
  }
}

initWorkspace();
