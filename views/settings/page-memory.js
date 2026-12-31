/** 记忆管理：按会话浏览段落、情节、图谱、时间线、来源和人物画像。 */
import {
  Activity, Badge, BookOpenText, Button, Card, CardContent, CardHeader, CardTitle, Checkbox,
  DashboardTabBar, DashboardTabTrigger, Dialog, DialogBody, DialogContent, DialogFooter, DialogHeader,
  DialogTitle, FileText, History, Input, MemoryMiniTabs, MessageSquareText, RefreshCw, ScrollArea,
  Search, Select, SelectContent, SelectItem, SelectTrigger, SelectValue, SwitchField, Tabs, TabsList,
  TabsTrigger, Textarea, Trash2, cn, html, useEffect, useRef, useState,
} from "./dashboard.js";
import { Editor, LoadError, SessionSelect, bridge, confirmAction, notify, when } from "./lib.js";

const areas = {
  records: { label: "记忆查询", views: { "records/search": "综合搜索", paragraphs: "记忆段落", graph: "知识图谱", profiles: "人物画像", sources: "来源" } },
  timeline: { label: "记忆流", views: { timeline: "时间线" } },
  inspection: { label: "记忆检修", views: { episodes: "情景记忆", profiles: "画像维护" } },
  delete: { label: "记忆抹除", views: { paragraphs: "记忆段落" } },
};
const viewHints = {
  "records/search": "按关键词查找段落、实体、关系和情景记忆。选择会话或记录类型可缩小范围。",
  paragraphs: "查看记忆原文和向量状态。勾选段落可批量删除，全选只包含已载入的段落。",
  graph: "查看人物和事物之间的关系。切换「包含已冻结」只改变显示范围，不会唤醒关系。",
  sources: "按来源统计记忆段落和情景记忆，点击一项可查看详情。",
  timeline: "按时间查看记忆的新增、更新和删除记录。可按会话及起止日期筛选。",
  episodes: "检查由同一来源的相邻段落整理出的事件摘要。点击记录可查看详情。",
};
const emptyMaintenance = { evidence: null, aliases: null, loading: false, error: null };
const records = { paragraph: "段落", entity: "实体", relation: "关系", episode: "情景记忆" };
const events = {
  paragraph_created: "段落新增", paragraph_updated: "段落更新",
  paragraph_deleted: "段落删除", episode_created: "情节新增",
};
const icons = { profiles: MessageSquareText, graph: Activity, timeline: History, episodes: BookOpenText };
const metrics = { paragraphs: "段落", vectorized: "已向量化", entities: "实体", relations: "关系", inactive_relations: "已冻结", episodes: "情节", person_profiles: "画像" };

function sourceName(source, chat) {
  if (source === `chat_summary:${chat}`) return "聊天摘要";
  if (source === "chat") return "聊天消息";
  if (source === "note") return "笔记";
  return source || "无来源";
}

const actions = {
  image_jobs: "失败图片", retry_image_jobs: "重试全部失败图片", discard_image_jobs: "清除全部失败任务及暂存图片",
  facts: "人物事实", feedback: "反馈任务", runtime: "维护队列", preview: "预览向量重建",
  retract: "撤回", restore: "恢复", rollback: "回滚", paragraph_backfill_once: "补齐一批向量", rebuild_all_vectors: "重建全部向量",
};

const actionHints = {
  image_jobs: "仅显示已用完自动重试次数的任务。重试和清除作用于全部失败任务，不影响已入库的图片。",
  facts: "检查人物事实的来源与状态。撤回会停用该条事实，之后可以恢复。",
  feedback: "查看记忆反馈任务的处理结果。回滚用于撤销对应任务的处理。",
  runtime: "查看后台任务和积压情况。补齐一批向量只处理待回填段落，会调用嵌入模型。",
  preview: "预览不会修改数据。确认重建后会为整个记忆库重新计算向量，可能产生模型费用。",
};

function Maintenance({ close }) {
  const [panel, setPanel] = useState("facts");
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  async function run(action, payload) {
    const write = !!payload;
    if (write && !await confirmAction(action === "rebuild_all_vectors"
      ? "将重建整个记忆库的向量，可能耗时较长并产生模型费用。确定继续？"
      : `确认${actions[action]}${payload.claim_id || payload.task_id || ""}？`, { title: actions[action] })) return;
    setBusy(true);
    setError(null);
    try {
      if (!write) { setPanel(action); setData(null); }
      let result = await bridge.apiPost("memory/admin", { action, ...payload, confirmed: write });
      if (write) {
        notify(`${actions[action]}成功`);
        if (payload.claim_id || payload.task_id || panel === "image_jobs") result = await bridge.apiPost("memory/admin", { action: panel });
        else setPanel("runtime");
      }
      setData(result);
    } catch (e) { setError(e); }
    finally { setBusy(false); }
  }
  useEffect(() => { run("facts"); }, []);
  return html`<${Editor} title="记忆维护" close=${close} className="sm:max-w-3xl">
    <div className="flex flex-wrap gap-2">
      ${["facts", "feedback", "runtime", "image_jobs", "preview"].map(key => html`<${Button} size="sm" key=${key} disabled=${busy}
        variant=${panel === key ? "default" : "outline"} onClick=${() => run(key)}>${actions[key]}<//>`)}
    </div>
    <p className="text-muted-foreground text-[13px] leading-5">${actionHints[panel]}</p>
    ${error && html`<p role="alert" className="text-destructive">${error.message}</p>`}
    ${busy && html`<p>正在处理…</p>`}
    ${panel === "image_jobs" && data && html`<div className="flex flex-wrap gap-2">
      <${Button} disabled=${busy || !data.total} variant="outline" onClick=${() => run("retry_image_jobs", {})}>重试全部 (${data.total})<//>
      <${Button} disabled=${busy || !data.total} variant="destructive" onClick=${() => run("discard_image_jobs", {})}>清除全部<//>
    </div>`}
    ${data?.items ? html`<p className="text-xs text-muted-foreground">最近 ${data.items.length} 条 · 最多显示 100 条</p>
      ${data.items.map(row => {
        if (panel === "image_jobs") return html`<div className="border-b py-3 text-sm break-all" key=${`${row.session_id}:${row.message_id}`}>
          <p>${row.session_name} · 消息 ${row.message_id} · 尝试 ${row.attempts} 次</p>
          <p className="text-xs text-muted-foreground">${row.last_error}</p>
        </div>`;
        const action = row.claim_id ? row.status === "active" ? "retract" : "restore" : "rollback";
        return html`<div className="flex items-center gap-3 border-b py-3 text-sm" key=${row.claim_id || row.task_id}>
          <div className="min-w-0 flex-1 break-all"><p>${row.value_text || row.query_text || `任务 #${row.task_id}`}</p>
            <p className="text-xs text-muted-foreground">${row.claim_id ? [row.scope_id, row.authority, row.stability, row.status].join(" · ") : [row.task_status, row.decision, row.rollback_status].join(" · ")}</p></div>
          <${Button} size="xs" variant="outline" disabled=${busy} onClick=${() => run(action, row.claim_id ? { claim_id: row.claim_id } : { task_id: row.task_id })}>${actions[action]}<//>
        </div>`;
      })}` : data && html`<pre className="my-3 whitespace-pre-wrap break-all text-xs">${JSON.stringify(data, null, 2)}</pre>
      ${panel === "runtime" && html`<${Button} disabled=${busy} variant="outline" onClick=${() => run("paragraph_backfill_once", {})}>补齐一批向量<//>`}
      ${panel === "preview" && html`<${Button} disabled=${busy} variant="destructive" onClick=${() => run("rebuild_all_vectors", {})}>重建全部向量<//>`}`}
  <//>`;
}

export function MemoryPage() {
  const [admin, setAdmin] = useState(false);
  const [query, setQuery] = useState({ area: "records", view: "records/search", chat_id: "", offset: 0 });
  const [keyword, setKeyword] = useState("");
  const [stats, setStats] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(new Set());
  const [detail, setDetail] = useState(null);
  const [profileTarget, setProfileTarget] = useState(null);
  const [showAutoProfile, setShowAutoProfile] = useState(false);
  const [profile, setProfile] = useState("");
  const [aliasText, setAliasText] = useState("");
  const [evidenceLimit, setEvidenceLimit] = useState("12");
  const [maintenance, setMaintenance] = useState(emptyMaintenance);
  const [busy, setBusy] = useState(false);
  const [showStats, setShowStats] = useState(false);
  const maintenanceRequest = useRef(0);
  const { area, view, chat_id, offset, filters = {}, search } = query;
  const views = areas[area].views;
  const profileQuery = area === "records" && view === "profiles";
  const profileMaintenance = area === "inspection" && view === "profiles";
  const pending = result?.query !== query;
  const items = pending && !offset ? [] : result?.items ?? [];
  const hashes = items.filter(item => view === "paragraphs" || item.type === "paragraph").map(item => item.hash);
  const names = stats?.session_names ?? {};
  const relation = view === "graph" && !filters.types;
  const title = item => {
    if (view === "profiles") return item.name || item.person_id;
    if (view === "timeline") return events[item.type];
    if (view === "sources") return sourceName(item.source, item.chat_id);
    if (relation) return `${item.subject} ${item.predicate} ${item.object}`;
    return item.title || item.content;
  };
  const chatName = item => names[item.chat_id] || item.chat_id || "未指定会话";
  const stamp = item => when(item.occurred_at ?? item.latest_at ?? item.updated_at ?? item.created_at);
  const contents = item => item.profile ?? item.evidence ?? (item.type === "paragraph_deleted" ? item.hash : item.content);
  const profilePath = profileTarget && `profiles/${profileTarget.person_id}`;
  const limit = Math.max(1, Math.min(parseInt(evidenceLimit, 10) || 12, 100));
  const maintenanceBusy = busy || maintenance.loading || !maintenance.evidence;

  const refresh = patch => {
    setError(null);
    setDetail(null);
    if (!patch.offset) setSelected(new Set());
    setQuery(current => ({ ...current, offset: 0, ...patch }));
  };
  function openTab(nextArea, nextView = Object.keys(areas[nextArea].views)[0], chat = chat_id, nextFilters = {}) {
    setKeyword("");
    refresh({ area: nextArea, view: nextView, chat_id: chat, filters: nextFilters, search: "" });
  }

  useEffect(() => {
    if (profileMaintenance) return undefined;
    let active = true;
    const { start, end, ...params } = filters;
    if (start) params.time_start = new Date(`${start}T00:00:00`).getTime() / 1000;
    if (end) params.time_end = new Date(`${end}T23:59:59.999`).getTime() / 1000;
    if (params.time_start > params.time_end) {
      setError(new Error("结束日期不能早于开始日期"));
      return undefined;
    }
    if (search) params[view === "paragraphs" || view === "profiles" ? "keyword" : "query"] = search;
    const path = view === "graph" && filters.types ? "records/search" : view;
    const querySnapshot = query;
    Promise.all([
      bridge.apiGet(`memory/${path}`, { ...params, chat_id, offset, limit: 40 }),
      stats || bridge.apiGet("memory/stats"),
    ]).then(([page, counts]) => {
      if (!active) return;
      setStats(counts);
      setResult(previous => {
        const previousItems = offset && previous?.query ? previous.items : [];
        return { query: querySnapshot, items: [...previousItems, ...page.items], more: page.has_more };
      });
    }).catch(loadError => { if (active) setError(loadError); });
    return () => { active = false; };
  }, [query]);

  async function loadMaintenance({ forceRefresh = false, evidence, aliases, resetProfile = false } = {}) {
    const requestId = ++maintenanceRequest.current;
    const params = { chat_id: profileTarget.chat_id };
    setMaintenance(current => ({ ...current, loading: true, error: null }));
    try {
      const [nextEvidence, nextAliases] = await Promise.all([
        evidence ?? bridge.apiGet(`memory/${profilePath}/evidence`, { ...params, limit, force_refresh: forceRefresh }),
        aliases ?? bridge.apiGet(`memory/${profilePath}/aliases`, params),
      ]);
      if (requestId !== maintenanceRequest.current) return;
      if (resetProfile || !maintenance.evidence || profile === maintenance.evidence.profile_text) {
        setProfile(nextEvidence.profile_text);
      }
      if (aliases || !maintenance.aliases || aliasText === maintenance.aliases.effective_aliases.join("\n")) {
        setAliasText(nextAliases.effective_aliases.join("\n"));
      }
      setMaintenance({ evidence: nextEvidence, aliases: nextAliases, loading: false, error: null });
      if (forceRefresh && nextEvidence.refresh_error) notify(`画像刷新失败：${nextEvidence.refresh_error}`, true);
    } catch (loadError) {
      if (requestId !== maintenanceRequest.current) return;
      setMaintenance(current => ({ ...current, loading: false, error: loadError }));
      notify(loadError.message, true);
    }
  }

  useEffect(() => {
    if (!profileMaintenance || !profileTarget) return;
    loadMaintenance();
    return () => {
      maintenanceRequest.current++;
      setMaintenance(emptyMaintenance);
      setProfile("");
      setAliasText("");
    };
  }, [profileMaintenance, profileTarget?.person_id, profileTarget?.chat_id]);

  async function update(action, payload, message) {
    const requestId = maintenanceRequest.current;
    setBusy(true);
    try {
      const data = await bridge.apiPost(`memory/${action}`, payload);
      if (action === "delete") {
        notify(`已删除 ${data.removed} 条`);
        setStats(null);
        refresh({});
        return;
      }
      if (requestId !== maintenanceRequest.current) return;
      if (data.refresh_error) notify(`${message}，但画像刷新失败：${data.refresh_error}`, true);
      else notify(data.refreshed ? `${message}，画像已刷新` : message);
      if (action === "profiles/override") {
        await loadMaintenance({ resetProfile: true, forceRefresh: data.cleared && !maintenance.evidence.auto_profile_text });
      } else if (data.refreshed_evidence) {
        await loadMaintenance({ evidence: data.refreshed_evidence });
      } else {
        await loadMaintenance({ aliases: data });
      }
    } catch (updateError) {
      notify(updateError.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function changeProfileOverride(clear) {
    if (clear && !await confirmAction("撤销人工覆盖后将恢复自动维护。", { title: "撤销覆盖", okText: "撤销" })) return;
    const { person_id, chat_id, name } = profileTarget;
    await update("profiles/override", { person_id, chat_id, name, content: clear ? "" : profile },
      clear ? "已恢复自动维护" : "已更新人物画像");
  }

  async function correctEvidence(item) {
    const effect = item.evidence_type === "relation" ? "停用这条关系" : "软删除当前会话中的原段落";
    const message = `确认纠错这条画像证据？操作将${effect}，可能影响其他记忆或关系引用。`;
    if (!await confirmAction(message, { title: "纠错画像证据", okText: "纠错并刷新" })) return;
    await update(`${profilePath}/evidence/correct`, {
      chat_id: profileTarget.chat_id, hash: item.hash, evidence_type: item.evidence_type, limit, refresh: true,
    }, "画像证据已纠错");
  }

  async function changeAliases(restore) {
    const chat_id = profileTarget.chat_id;
    if (restore) {
      if (!await confirmAction("确认恢复可信自动别名？该人物在所有会话中的人工别名都会被删除。", { title: "恢复自动别名", okText: "恢复" })) return;
      await update(`${profilePath}/aliases/delete`, { chat_id }, "已恢复可信自动别名");
      return;
    }
    const aliases = aliasText.split(/\r?\n/).map(item => item.trim()).filter(Boolean);
    if (!aliases.length) {
      notify("至少需要保留一个人物别名", true);
      return;
    }
    await update(`${profilePath}/aliases`, { chat_id, aliases, updated_by: "webui", source: "webui" }, "人物别名已保存");
  }

  function addAlias(alias) {
    const value = alias.trim();
    const aliases = aliasText.split(/\r?\n/).map(item => item.trim()).filter(Boolean);
    if (!value || aliases.some(item => item.toLowerCase() === value.toLowerCase())) return;
    setAliasText([...aliases, value].join("\n"));
  }

  const maintenanceBody = html`<div className="grid min-h-0 gap-4 lg:grid-cols-2">
    <${Card} className="min-w-0">
      <${CardHeader} className="space-y-2">
        <${CardTitle}>支撑证据<//>
        <div className="flex flex-wrap items-center gap-2">
          <${Input} type="number" min="1" max="100" className="h-8 w-20" aria-label="证据数量" value=${evidenceLimit} onChange=${event => setEvidenceLimit(event.target.value)}/>
          <${Button} size="sm" variant="outline" disabled=${maintenance.loading || busy} onClick=${() => loadMaintenance({ forceRefresh: true })}><${RefreshCw}/>刷新证据<//>
          <span className="text-muted-foreground text-xs">显示条数 · 共 ${maintenance.evidence?.evidence_count ?? 0} 条</span>
        </div>
        <p className="text-muted-foreground text-xs">纠错会软删除段落或停用关系，可能影响其他记忆引用。</p>
      <//>
      <${CardContent} className="space-y-2">
        ${maintenance.error && html`<${LoadError} error=${maintenance.error} retry=${() => loadMaintenance()}/>`}
        <${ScrollArea} className="h-[min(36rem,55dvh)] rounded-md border" scrollbars="vertical">
          <div className="space-y-2 p-3">
            ${maintenance.loading && !maintenance.evidence ? "正在加载画像证据" : maintenance.evidence?.evidence?.length ? maintenance.evidence.evidence.map(item => html`
              <div key=${item.evidence_key || item.hash} className="rounded-md border p-3">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <${Badge} variant="outline">${item.evidence_type}<//>
                  ${item.source && html`<span className="text-muted-foreground break-all">${sourceName(item.source, item.chat_id)}</span>`}
                  ${item.confidence != null && html`<span className="text-muted-foreground">置信度 ${Math.round(item.confidence * 100)}%</span>`}
                </div>
                <p className="mt-2 whitespace-pre-wrap break-words text-sm">${item.content}</p>
                <div className="mt-2 flex items-center justify-between gap-2">
                  <code className="text-muted-foreground min-w-0 break-all text-[11px]">${item.hash}</code>
                  ${item.deletable ? html`<${Button} size="xs" variant="destructive" disabled=${maintenanceBusy} onClick=${() => correctEvidence(item)}><${Trash2}/>纠错并刷新<//>` : html`<span className="text-muted-foreground text-xs">${item.not_deletable_reason || "不可操作"}</span>`}
                </div>
              </div>`) : html`<p className="text-muted-foreground p-6 text-center text-sm">当前没有可展示的支撑证据</p>`}
          </div>
        <//>
      <//>
    <//>
    <${Card} className="min-w-0">
      <${CardHeader}>
        <${CardTitle}>别名维护<//>
        <p className="text-muted-foreground text-xs">人工别名会替代这个人在所有会话中的自动别名。候选来自当前会话中与该人物同时出现的实体。</p>
      <//>
      <${CardContent} className="space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <${Badge} variant=${maintenance.aliases?.has_override ? "secondary" : "outline"}>${maintenance.aliases?.has_override ? "人工别名生效中" : "可信自动别名生效中"}<//>
          ${(maintenance.aliases?.derived_aliases || []).map(alias => html`<${Badge} key=${alias} variant="outline">${alias}<//>`)}
        </div>
        ${(maintenance.aliases?.suggested_aliases || []).length > 0 && html`<div className="space-y-2">
          <p className="text-muted-foreground text-xs">待确认候选</p>
          <div className="flex flex-wrap gap-2">
            ${maintenance.aliases.suggested_aliases.map(alias => html`<${Button} key=${alias} size="sm" variant="outline" disabled=${maintenanceBusy} onClick=${() => addAlias(alias)}>${alias}<//>`)}
          </div>
        </div>`}
        <${Textarea} aria-label="当前有效别名" value=${aliasText} className="min-h-32" placeholder="每行一个别名" disabled=${maintenanceBusy} onChange=${event => setAliasText(event.target.value)}/>
        <div className="flex flex-wrap gap-2">
          <${Button} disabled=${maintenanceBusy} onClick=${() => changeAliases(false)}>保存别名<//>
          <${Button} variant="outline" disabled=${maintenanceBusy || !maintenance.aliases?.has_override} onClick=${() => changeAliases(true)}>恢复可信自动别名<//>
        </div>
      <//>
    <//>
    <${Card} className="min-w-0 lg:col-span-2">
      <${CardHeader}>
        <${CardTitle}>画像覆写<//>
        <p className="text-muted-foreground text-xs">用人工画像固定展示结果，保存空内容请使用撤销覆盖。</p>
      <//>
      <${CardContent} className="space-y-3">
        <${Textarea} aria-label="人物画像覆写" value=${profile} className="min-h-48" disabled=${maintenanceBusy} onChange=${event => setProfile(event.target.value)}/>
        <div className="flex flex-wrap gap-2">
          <${Button} disabled=${maintenanceBusy || !profile.trim()} onClick=${() => changeProfileOverride(false)}>保存画像覆写<//>
          <${Button} variant="outline" disabled=${maintenanceBusy || !maintenance.evidence?.has_manual_override} onClick=${() => changeProfileOverride(true)}>撤销覆盖<//>
        </div>
      <//>
    <//>
  </div>`;

  return html`<div data-memory-console-page="true" data-memory-fixed-page="true" className="bg-background flex h-full min-h-0 min-w-0 flex-col">
    <div className="min-h-0 min-w-0 flex-1 overflow-y-auto lg:flex lg:flex-col lg:overflow-hidden">
      <div className="memory-console-density mx-auto flex w-full max-w-[1800px] flex-col gap-4 px-4 py-2 xl:px-5 lg:min-h-0 lg:flex-1 lg:overflow-hidden">
        <${Tabs} value=${area} onValueChange=${value => openTab(value)} className="flex min-w-0 flex-col gap-2 lg:min-h-0 lg:flex-1 lg:overflow-hidden">
          <div data-memory-console-tab-row="true" className="border-border/40 -mx-4 flex shrink-0 flex-wrap items-center gap-2 border-b px-4 py-0 xl:-mx-5 xl:px-5">
            ${[["records", "timeline"], ["inspection", "delete"]].map(group => html`
              <${DashboardTabBar} key=${group[0]} variant="grid" className="w-full max-w-full self-stretch grid-cols-2 py-0 sm:w-fit sm:auto-cols-max sm:grid-flow-col sm:grid-cols-none">
                ${group.map(value => html`<${DashboardTabTrigger} key=${value} value=${value} data-tour=${`memory-tab-${value}`} className="h-8 px-3 py-1 text-xs sm:py-1">${areas[value].label}<//>`)}
              <//>`)}
            <${Button} className="ml-auto" size="sm" variant="outline" onClick=${() => setAdmin(true)}>事实与任务<//>
            ${admin && html`<${Maintenance} close=${() => setAdmin(false)}/>`}
            <${Button} size="sm" variant="outline" disabled=${!stats} onClick=${() => setShowStats(true)}>记忆状态<//>
          </div>
          ${Object.keys(views).length > 1 && html`<${Tabs} value=${view} onValueChange=${value => openTab(area, value)}>
            ${area === "inspection" ? html`<${TabsList} className="grid h-auto w-full grid-cols-2 gap-2">
              ${Object.entries(views).map(([key, label]) => html`<${TabsTrigger} key=${key} value=${key}>${label}<//>`)}
            <//>` : html`<${MemoryMiniTabs} items=${Object.entries(views).map(([value, label]) => ({ value, label }))}/>`}
          <//>`}
          ${viewHints[view] && html`<p className="text-muted-foreground text-[13px] leading-5">${area === "delete"
            ? "先选择会话并核对段落原文，再勾选要抹除的记忆。删除的是长期记忆，不会删除平台聊天记录。"
            : viewHints[view]}</p>`}
          ${profileMaintenance ? html`<div className="min-h-0 flex-1 overflow-y-auto">
            ${profileTarget ? html`<div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0"><h2 className="truncate text-lg font-semibold">${profileTarget.name || profileTarget.person_id}</h2><p className="text-muted-foreground break-all text-xs">${profileTarget.person_id} · ${chatName(profileTarget)}</p></div>
                <${Button} size="sm" variant="outline" onClick=${() => openTab("records", "profiles")}>换一个人物<//>
              </div>
              ${maintenanceBody}
            </div>` : html`<${Card} className="flex min-h-40 items-center justify-center border-dashed p-6 text-center"><div className="space-y-3"><p className="text-muted-foreground text-sm">请先在「记忆查询 → 人物画像」中选择一个人物。</p><${Button} variant="outline" onClick=${() => openTab("records", "profiles")}>前往人物画像查询<//></div><//>`}
          </div>` : html`
            <form className="flex min-w-0 shrink-0 flex-wrap items-center gap-3" onSubmit=${event => { event.preventDefault(); refresh({ search: keyword.trim() }); }}>
              <div className="relative flex-[1_1_14rem] max-sm:basis-full"><${Search} className="text-muted-foreground pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2"/><${Input} type="search" id="memory-record-query" value=${keyword} onChange=${event => setKeyword(event.target.value)} aria-label="搜索记忆" placeholder="搜索记忆、名称或关系" className="h-9 pl-9"/></div>
              <${SessionSelect} names=${names} value=${chat_id} onChange=${id => refresh({ chat_id: id, filters: {} })}/>
              ${["graph", "records/search"].includes(view) && html`<${Select} value=${filters.types || "all"} onValueChange=${value => refresh({ filters: value === "all" ? {} : { types: value } })}><${SelectTrigger} aria-label="记录类型" className="h-9 w-40 min-w-0 max-sm:flex-1"><${SelectValue}/><//><${SelectContent}><${SelectItem} value="all">${view === "graph" ? "图谱关系" : "全部类型"}<//>${Object.entries(records).map(([key, label]) => html`<${SelectItem} key=${key} value=${key}>${label}<//>`)}<//><//>`}
              ${relation && html`<${SwitchField} label="包含已冻结" aria-description="同时显示已冻结的关系，不改变关系状态。" checked=${!!filters.include_inactive} onCheckedChange=${value => refresh({ filters: { ...filters, include_inactive: value } })}/>`}
              ${view === "timeline" && [["start", "开始日期"], ["end", "结束日期"]].map(([key, label]) => html`<${Input} key=${key} type="date" className="w-40" aria-label=${label} value=${filters[key] || ""} onChange=${event => refresh({ filters: { ...filters, [key]: event.target.value } })}/>`)}
              ${(filters.source !== undefined || filters.node) && html`<${Button} type="button" variant="outline" size="sm" onClick=${() => refresh({ filters: {} })}>${filters.node || sourceName(filters.source, chat_id)} ×<//>`}
              <${Button} type="submit" size="sm">搜索<//><${Button} type="button" variant="outline" size="icon-sm" aria-label="刷新查询" onClick=${() => { setStats(null); refresh({}); }}><${RefreshCw}/><//>
            </form>
            <${Card} className="flex min-h-0 flex-1 flex-col overflow-hidden">
              <${CardHeader} data-memory-records-result-header="true" className="mb-0! shrink-0 flex-row flex-wrap items-center space-y-0 gap-x-3 gap-y-1 border-b-0! shadow-none!">
                ${profileQuery && html`<div className="mr-auto basis-full"><div className="text-sm font-medium">人物画像查询</div><p className="text-muted-foreground mt-1 text-xs">点击人物查看只读画像。编辑、证据纠错和别名维护请进入「记忆检修 → 画像维护」。</p></div>`}
                ${hashes.length > 0 && html`<label className="flex cursor-pointer items-center gap-2 text-sm"><${Checkbox} aria-label="全选段落" size="sm" disabled=${pending || busy} checked=${selected.size === hashes.length ? true : selected.size > 0 ? "indeterminate" : false} onCheckedChange=${checked => setSelected(new Set(checked ? hashes : []))}/>全选段落</label>`}
                ${selected.size > 0 && html`<${Button} variant="destructive" size="xs" disabled=${pending || busy} onClick=${async () => { if (await confirmAction(`删除选中的 ${selected.size} 条记忆段落？`, { title: "删除记忆", okText: "删除" })) await update("delete", { hashes: [...selected], chat_id }); }}><${Trash2}/>删除 ${selected.size} 条<//>`}
                <span className="text-muted-foreground ml-auto text-xs">${views[view]} · 已载入 ${items.length} 条</span>
              <//>
              <div className="flex min-h-0 flex-1 flex-col px-3 pb-3 sm:px-4 sm:pb-4"><${ScrollArea} key=${view} data-memory-delete-screen="true" className="bg-background h-[60dvh] min-h-0 flex-none rounded-lg border lg:h-auto lg:flex-1" scrollbars="vertical"><${CardContent} className="space-y-2 border-0! pt-3 shadow-none!">
                <div inert=${pending || busy} className="space-y-2">${items.map(item => html`<div key=${JSON.stringify([item.type, item.hash, item.chat_id, item.source, item.person_id, item.occurred_at])} data-memory-record-row="true" className=${cn("flex items-stretch rounded-md border transition-colors", view === "profiles" && profileTarget?.person_id === item.person_id && profileTarget?.chat_id === item.chat_id && "border-primary bg-primary/5")}>
                  ${(view === "paragraphs" || item.type === "paragraph") && html`<label className="flex shrink-0 cursor-pointer items-start py-3 pr-1 pl-3"><${Checkbox} size="sm" aria-label="选择段落" checked=${selected.has(item.hash)} onCheckedChange=${checked => { const next = new Set(selected); if (checked) next.add(item.hash); else next.delete(item.hash); setSelected(next); }}/></label>`}
                  <button type="button" data-memory-record-button="true" onClick=${() => { if (profileQuery) { setProfileTarget(item); setShowAutoProfile(false); } setDetail(item); }} className="hover:bg-muted/60 focus-visible:ring-ring flex w-full min-w-0 items-start gap-3 rounded-md px-3 py-2.5 text-left transition focus-visible:ring-2 focus-visible:outline-none">
                    <span className="mt-0.5 flex w-12 flex-none flex-col items-center gap-1"><span className="bg-muted flex h-7 w-7 items-center justify-center rounded-md"><${icons[view] || FileText} size=${14}/></span><span className="text-muted-foreground text-xs font-medium">${records[item.type] || views[view]}</span></span>
                    <span className="min-w-0 flex-1 break-all"><span className="line-clamp-2 text-sm font-medium">${title(item)}</span>${contents(item) && title(item) !== contents(item) && html`<span className="text-muted-foreground mt-1 line-clamp-2 text-xs">${contents(item)}</span>`}<span className="text-muted-foreground mt-1.5 flex flex-wrap items-center gap-2 text-xs">${item.is_inactive ? html`<${Badge} variant="outline">已冻结<//>` : null}${view === "profiles" && (item.is_override ? "人工覆盖" : "自动维护")}${view === "paragraphs" && (item.has_vector ? "已向量化" : "未向量化")}${view === "sources" && `段落 ${item.paragraphs} · 情景记忆 ${item.episodes}`}<span>${chatName(item)}</span><span>${stamp(item)}</span></span></span>
                  </button>
                </div>`)}</div>
                ${error ? html`<${LoadError} error=${error} retry=${() => refresh({ offset })}/>` : pending ? "正在查询" : !items.length ? "没有符合条件的记录" : result.more && html`<${Button} variant="outline" onClick=${() => refresh({ offset: items.length })}>加载更多<//>`}
              <//><//></div>
            <//>
          `}
        <//>
      </div>
    </div>
    ${showStats && html`<${Editor} title="记忆状态" close=${() => setShowStats(false)}><div className="grid grid-cols-2 gap-3 text-sm">${Object.entries(metrics).map(([key, label]) => html`<span key=${key}>${label} ${stats[key]}</span>`)}</div><//>`}
    ${detail && profileQuery && html`<${Dialog} modal=${false} open onOpenChange=${open => !open && setDetail(null)}><${DialogContent} side="right" hideOverlay aria-describedby=${undefined} className="[--dialog-width:36rem]" onInteractOutside=${event => { const source = event.detail.originalEvent; if (source.type === "focusin" || source.target.closest('[data-memory-record-button="true"]')) event.preventDefault(); }}>
      <${DialogHeader}><${DialogTitle}>人物画像详情<//><//>
      <${DialogBody}><div className="space-y-3 break-all text-sm">
        <div className="text-muted-foreground">${chatName(detail)} · ${stamp(detail)}</div>
        <strong>${title(detail)}</strong>
        <p>证据 ${detail.evidence_count} 条 · ${detail.is_override ? "人工覆盖" : "自动维护"}</p>
        ${detail.is_override && html`<div className="flex flex-wrap gap-2">
          <${Button} size="sm" variant=${showAutoProfile ? "outline" : "default"} aria-pressed=${!showAutoProfile} onClick=${() => setShowAutoProfile(false)}>画像覆写<//>
          <${Button} size="sm" variant=${showAutoProfile ? "default" : "outline"} aria-pressed=${showAutoProfile} onClick=${() => setShowAutoProfile(true)}>自动画像<//>
        </div>`}
        <${Textarea} aria-label="人物画像" readOnly value=${showAutoProfile ? detail.auto_profile_text : detail.profile} placeholder="暂无自动画像" className="min-h-48 bg-muted/30"/>
        <p className="text-muted-foreground text-xs">查询页面仅用于查看。需要编辑、纠错证据或维护别名时，请进入「记忆检修 → 画像维护」。</p>
      </div><//>
      <${DialogFooter}><${Button} onClick=${() => openTab("inspection", "profiles")}>前往画像维护<//><//>
    <//><//>`}
    ${detail && !profileQuery && !profileMaintenance && html`<${Dialog} modal=${false} open onOpenChange=${open => !open && setDetail(null)}><${DialogContent} side="right" hideOverlay aria-describedby=${undefined} className="[--dialog-width:36rem]"><${DialogHeader}><${DialogTitle}>${records[detail.type] || views[view]}详情<//><//><${DialogBody}><div className="space-y-3 break-all text-sm"><div className="text-muted-foreground">${chatName(detail)} · ${stamp(detail)}</div><strong>${title(detail)}</strong>${contents(detail) && title(detail) !== contents(detail) && html`<p className="whitespace-pre-wrap">${relation && "支撑段落 · "}${contents(detail)}</p>`}${view === "paragraphs" && html`<p>命中 ${detail.access_count} 次 · ${detail.has_vector ? "已向量化" : "未向量化"}</p>`}${view === "episodes" && html`<p>${detail.paragraph_count} 条段落 · ${when(detail.time_start)} 至 ${when(detail.time_end)}</p>`}${relation && html`<p>置信度 ${Math.round(detail.confidence * 100)}% · 保留强度 ${detail.retention_strength.toFixed(2)}</p>`}${(relation ? [detail.subject, detail.object] : ["entity", "relation"].includes(detail.type) ? [detail.title] : []).map((node, i) => html`<${Button} key=${i} variant="outline" title=${`查看与「${node}」有关的关系`} onClick=${() => { setDetail(null); openTab("records", "graph", detail.chat_id, { node, include_inactive: !!filters.include_inactive }); }}>${node}<//>`)}${detail.source && html`<p>来源 · ${sourceName(detail.source, detail.chat_id)}</p>`}${view === "sources" && ["paragraphs", "episodes"].filter(key => detail[key]).map(key => html`<${Button} key=${key} variant="outline" onClick=${() => { setDetail(null); openTab(key === "episodes" ? "inspection" : "records", key, detail.chat_id, { source: detail.source }); }}>${key === "episodes" ? "情景记忆" : "记忆段落"} ${detail[key]} 条<//>`)}</div><//><//><//>`}
  </div>`;
}
