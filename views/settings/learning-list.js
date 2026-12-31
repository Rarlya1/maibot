/** 学习页。桌面的文件夹标签由各子页注入统计，手机版使用独立页签。 */
import {
  BookOpenText, Button, ChatScopeFilterPanel, DashboardFolderTab, DashboardFolderTabBar,
  DataBrowserLayout, DataToolbar, MessageSquareText, MetricStrip, RefreshCw, Smile, Tabs,
  TabsContent, TabsList, TabsTrigger, Trash2, html, useEffect, useMediaQuery, useState,
} from "./dashboard.js";
import { LoadError, bridge, confirmAction, notify } from "./lib.js";
import { EmojiManagementPage } from "./page-emoji.js";
import { expression } from "./page-expression.js";
import { jargon } from "./page-jargon.js";

const tabs = [
  { value: "expression", label: "表达方式", icon: MessageSquareText, description: "情境与风格", controls: expression },
  { value: "jargon", label: "黑话", icon: BookOpenText, description: "词条与释义", controls: jargon },
  { value: "emoji", label: "表情包", icon: Smile, description: "图片与描述" },
];

export function LearningPage() {
  const [tab, setTab] = useState("expression");
  const mobile = useMediaQuery("(max-width: 1023.98px)");
  const browserTabs = mobile ? undefined : summary => html`
    <${DashboardFolderTabBar} size="large" data-learning-tabs="true" aria-label="学习" trailing=${summary}>
      ${tabs.map(({ value, label, icon, description }) => html`
        <${DashboardFolderTab} key=${value} value=${value} icon=${html`<${icon}/>`} description=${description}>${label}<//>`)}
    <//>`;
  return html`<${Tabs} value=${tab} onValueChange=${setTab} className="flex h-full min-h-0 flex-col overflow-hidden">
    ${mobile && html`<div className="flex shrink-0 items-center gap-2 overflow-x-auto px-3 pt-3 sm:px-4">
      <${TabsList} aria-label="学习" className="w-auto shrink-0">
        ${tabs.map(({ value, label }) => html`<${TabsTrigger} key=${value} value=${value} size="sm" className="min-w-0 px-3 text-xs">${label}<//>`)}
      <//>
    </div>`}
    ${tabs.map(({ value, label, controls }) => html`<${TabsContent} key=${value} value=${value} className="mt-0 min-h-0 flex-1 overflow-hidden max-lg:overflow-y-auto">
      ${controls ? html`<${LearningList} label=${label} controls=${controls} browserTabs=${browserTabs}/>`
        : html`<${EmojiManagementPage} browserTabs=${browserTabs}/>`}
    <//>`)}
  <//>`;
}

/** 表达和黑话共用的列表。筛选条件由服务端处理，切换条件时清空选择。 */
function LearningList({ label, controls, browserTabs }) {
  const [query, setQuery] = useState({ session_id: "", search: "", page: 1, limit: 20, ...controls.initial });
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(new Set());
  const [detail, setDetail] = useState(null);
  const [collapsed, setCollapsed] = useState(false);
  const [busy, setBusy] = useState(false);
  const { session_id, page, limit, ...filters } = query;
  const path = `learning/${controls.resource}`;
  const names = data?.session_names ?? {};
  const loading = data?.query !== query;
  const items = loading ? [] : data.items;
  const ids = [...selected];
  const filter = patch => {
    setSelected(new Set());
    setError(null);
    setQuery(current => ({ ...current, page: 1, ...patch }));
  };
  useEffect(() => {
    let active = true;
    const timer = setTimeout(async () => {
      try {
        const result = await bridge.apiGet(path, { ...filters, session_id, limit, offset: (page - 1) * limit });
        if (!active) return;
        const last = Math.max(1, Math.ceil(result.total / limit));
        if (page > last) filter({ page: last });
        else setData({ ...result, query });
      } catch (error) {
        if (active) setError(error);
      }
    }, data && data.query.search !== query.search ? 300 : 0);
    return () => { active = false; clearTimeout(timer); };
  }, [query]);

  async function act(action, body, message) {
    setBusy(true);
    try {
      const result = await bridge.apiPost(`${path}/${action}`, body);
      const count = result.changed ?? result.removed;
      notify(count == null ? message : `${message}（${count} 条）`);
      setDetail(null);
      setSelected(new Set());
      setQuery(current => ({ ...current }));
    } catch (error) {
      notify(error.message, true);
    } finally {
      setBusy(false);
    }
  }
  async function remove(item) {
    const message = item ? `删除${label}「${item.content || item.situation}」？` : `删除选中的 ${ids.length} 条${label}？`;
    if (await confirmAction(message, { title: item ? `删除${label}` : "批量删除", okText: "删除" })) {
      await act("delete", { ids: item ? [item.id] : ids }, "已删除");
    }
  }
  const summary = data && html`<${MetricStrip} items=${controls.metrics(data.stats)}/>`;
  const sidebar = html`<${ChatScopeFilterPanel} density="compact" title="聊天范围" titleMeta=${`${Object.keys(names).length} 个`}
    items=${[{ id: "", label: "全部", description: "包含全部聊天", meta: data?.stats.total },
      ...Object.entries(names).map(([id, label]) => ({ id, label, title: label }))]}
    selectedItemId=${session_id} onItemSelect=${id => filter({ session_id: id })}
    collapsed=${collapsed} onCollapsedChange=${setCollapsed} collapseLabel="折叠范围列表" expandLabel="展开范围列表"
    listClassName="max-h-64 lg:max-h-none"/>`;
  const toolbar = html`<${DataToolbar} search=${query.search} onSearchChange=${search => filter({ search })} placeholder=${controls.search}
    actions=${[controls.filter(query, filter, data?.stats), html`<${Button} key="refresh" variant="outline" size="icon-sm" aria-label="刷新" onClick=${() => filter({ page })}><${RefreshCw}/><//>`]}>
    <p className="mt-2 text-muted-foreground text-[13px] leading-5">${controls.hint}</p>
    ${ids.length > 0 && html`<div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
      已选 ${ids.length} 条 ${controls.batch(ids, act)}
      <${Button} variant="destructive" size="xs" onClick=${() => remove()}><${Trash2}/>批量删除<//>
      <${Button} variant="ghost" size="xs" onClick=${() => setSelected(new Set())}>清空选择<//>
    </div>`}
  <//>`;
  return html`<div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden p-3 pb-4 sm:p-4" inert=${busy}>
    <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto lg:overflow-hidden">
      ${!browserTabs && summary}
      <${DataBrowserLayout} tabs=${browserTabs?.(summary)} sidebar=${sidebar}>
        ${error ? html`<${LoadError} error=${error} retry=${() => filter({ page })}/>` : html`
          <${controls.List} ...${controls.props(items, names, query, filter, act, setDetail)} className="min-h-0"
            toolbar=${toolbar} loading=${loading} total=${data?.total ?? 0} page=${page} pageSize=${limit}
            selectedIds=${selected} hideChatColumn=${!!session_id} onDelete=${remove}
            onToggleSelect=${id => {
              const next = new Set(selected);
              if (next.has(id)) next.delete(id); else next.add(id);
              setSelected(next);
            }} onToggleSelectAll=${() => setSelected(new Set(selected.size === items.length ? [] : items.map(item => item.id)))}
            onPageChange=${page => filter({ page })} onPageSizeChange=${limit => filter({ limit })}/>`}
      <//>
    </div>
    ${detail && html`<${controls.Detail} item=${detail} names=${names} close=${() => setDetail(null)} act=${act} busy=${busy}/>`}
  </div>`;
}
