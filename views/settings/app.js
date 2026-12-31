/** AstrBot 插件视图入口。各工作区共享一份配置与草稿。 */
import {
  Activity, Button, ChevronsUp, Command, CommandEmpty, CommandInput, CommandItem, CommandList,
  Dialog, DialogContent, DialogTitle, FileText, History, Input, MobilePageHeader, Moon, Popover,
  PopoverContent, PopoverTrigger, Save, Search, Settings, Sidebar, Sun, Tabs, TabsList, TabsTrigger,
  ThinkingIllustration, Toaster, TopbarMascot, Undo2, cn, createRoot, getConfigSearchField, html, menuSections,
  useEffect, useMediaQuery, useRef, useState,
} from "./dashboard.js";
import { configIndex } from "./config-groups.js";
import { LoadError, bridge, confirmAction, notify } from "./lib.js";
import { LearningPage } from "./learning-list.js";
import { MemoryPage } from "./page-memory.js";
import { PlannerPage } from "./page-planner-traces.js";
import { BotSettings, PromptManagement } from "./page-settings.js";

const bot = "/config/bot";
const prompts = "/config/prompts";
const logs = "/reasoning-process";
const pages = {
  [bot]: { title: "麦麦设置", short: "设置", component: BotSettings },
  "/resource/learning": { title: "学习", component: LearningPage },
  "/resource/knowledge-base": { title: "长期记忆", short: "记忆", component: MemoryPage },
  [prompts]: { title: "Prompt管理", short: "提示词", component: PromptManagement },
  [logs]: { title: "推理过程", short: "推理", component: PlannerPage, icon: History },
};
const sections = menuSections.map(section => ({
  ...section, items: section.items.filter(item => pages[item.path]),
})).filter(section => section.items.length);
const icons = Object.fromEntries(sections.flatMap(section => section.items.map(item => [item.path, item.icon])));
const initialNav = { section: "基础", groups: {}, pinned: [], advanced: false, scope: "group", dialog: null, target: null };

function Layout() {
  const mobile = useMediaQuery("(max-width: 1023.98px)");
  const [page, setPage] = useState(bot);
  const [nav, setNav] = useState(initialNav);
  const [config, setConfig] = useState(null);
  const [error, setError] = useState(null);
  const [values, setValues] = useState({});
  const [saving, setSaving] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [status, setStatus] = useState(null);
  const [search, setSearch] = useState("");
  const [mode, setMode] = useState("");
  const [dark, setDark] = useState(document.documentElement.dataset.theme === "dark");
  const main = useRef(null);
  const changes = config ? config.fields.filter(field => JSON.stringify(field.value) !== JSON.stringify(values[field.path])) : [];
  const invalid = changes.filter(field => (field.type === "int" || field.type === "float") && typeof values[field.path] !== "number");
  const canSave = !saving && changes.length > 0 && !invalid.length;
  const words = search.trim().toLowerCase().split(/\s+/);
  const active = pages[page];
  const navigate = path => {
    setPage(path);
    setNav(prev => ({ ...prev, dialog: null, target: null }));
    main.current.scrollTop = 0;
  };
  const change = (path, value) => setValues(prev => ({ ...prev, [path]: value }));
  function locate(field) {
    const isPrompt = field.section === "Prompt管理";
    setMode("");
    setSearch("");
    setPage(isPrompt ? prompts : bot);
    setNav(prev => ({
      ...prev, target: { ...field }, advanced: field.advanced || prev.advanced,
      section: isPrompt ? prev.section : field.section, prompt: isPrompt ? field.path : prev.prompt,
      scope: field.scope || prev.scope, groups: { ...prev.groups, [field.section]: field.group },
      dialog: field.dialog || (field.name === "talk_rule_groups" ? field.key : field.name?.startsWith("multiple_") ? "alternate" : null),
    }));
  }
  async function refresh() {
    if (saving) return;
    if (changes.length && !await confirmAction("重新读取会放弃本次未保存的修改。", { title: "刷新设置", okText: "放弃并刷新" })) return;
    setError(null);
    setConfig(null);
    try {
      await bridge.ready();
      document.title = bridge.t("views.settings.title", "MaiBot 设置");
      const data = await bridge.apiGet("settings");
      if (!data.fields.length) throw new Error("未读取到插件设置字段");
      setValues(Object.fromEntries(data.fields.map(field => [field.path, field.value])));
      setConfig(configIndex(data));
      const target = !config && getConfigSearchField(location.search);
      const field = target && data.fields.find(item => item.path === target || item.key === target);
      if (field) locate(field);
      else setNav(prev => ({ ...prev, dialog: null, target: null }));
    } catch (error) {
      setError(error);
    }
  }
  async function save() {
    if (!canSave) return;
    const payload = {};
    for (const { path, default: builtin } of changes) {
      let value = values[path];
      if (Array.isArray(value)) value = value.map(item => item.trim()).filter(Boolean);
      // 内置提示词用空串表示未覆盖，草稿始终显示实际文本。
      payload[path] = path.startsWith("prompt_") && value === builtin ? "" : value;
    }
    setSaving(true);
    try {
      const result = await bridge.apiPost("settings/save", { values: payload });
      const saved = new Map();
      for (const field of changes) {
        const value = result.values[field.path];
        field.value = field.path.startsWith("prompt_") && !value.trim() ? field.default : value;
        saved.set(field.path, field.value);
      }
      // 在途编辑和改回旧值都要保留，只清除已提交的版本。
      setValues(current => {
        const next = { ...current };
        for (const [path, value] of saved) if (current[path] === values[path]) next[path] = value;
        return next;
      });
      setStatus(null);
      notify(`已保存 ${changes.length} 项设置`);
    } catch (error) {
      notify(error.message, true);
    } finally {
      setSaving(false);
    }
  }
  useEffect(() => {
    refresh();
    const root = document.documentElement;
    const observer = new MutationObserver(() => setDark(root.dataset.theme === "dark"));
    observer.observe(root, { attributeFilter: ["data-theme"] });
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const keydown = event => {
      if (event.isComposing || !(event.ctrlKey || event.metaKey)) return;
      const key = event.key.toLowerCase();
      if (key !== "k" && key !== "s") return;
      event.preventDefault();
      if (!config || document.querySelector('[role="dialog"], [role="alertdialog"]')) return;
      if (key === "s") save();
      else { setSearch(""); setMode("search"); }
    };
    document.addEventListener("keydown", keydown);
    return () => document.removeEventListener("keydown", keydown);
  });
  const changeCount = invalid.length ? `${invalid.length} 项需修正` : `${changes.length} 项未保存`;
  const actions = html`<div className="flex shrink-0 items-center gap-2">
    ${changes.length > 0 && html`<${Button} variant="outline" size="sm" disabled=${saving} aria-label=${changeCount} onClick=${() => setMode("changes")}>${invalid.length || changes.length}<span className="max-sm:hidden">${invalid.length ? "项需修正" : "项未保存"}</span><//>`}
    ${(changes.length > 0 || page === bot) && html`<${Button} id="save" size="sm" disabled=${!canSave}
      title=${invalid.length ? "请先修正未填写或无效的数字" : "保存设置 (Ctrl S)"} aria-label="保存设置" onClick=${save}><${Save}/><span className="max-sm:hidden">${saving ? "保存中" : changes.length ? "保存" : "已保存"}</span><//>`}
    <${Popover} onOpenChange=${async open => {
      if (!open) return;
      try { setStatus(await bridge.apiGet("status")); } catch (error) { notify(error.message, true); }
    }}>
      <${PopoverTrigger} asChild><${Button} size="icon-sm" variant="ghost" data-dashboard-header-action="true" aria-label="运行状态" title="运行状态"><${Activity}/><//><//>
      <${PopoverContent} className="w-52 space-y-2 text-sm" align="end">
        <strong>运行状态</strong>
        ${status && [
          ["锁定会话", status.locked_sessions], ["待处理", status.pending_sessions], ["批处理中", status.batch_sessions], ["空闲退避", status.backoff_sessions],
          ["防抖", { off: "关闭", fast: "快速", natural: "自然", steady: "沉稳" }[status.debounce_mode]],
          ...(status.memory_missing_vector ? [["待补向量", status.memory_missing_vector]] : []),
        ].map(([label, value]) => html`<div key=${label} className="flex justify-between">${label}<b>${value}</b></div>`)}
      <//>
    <//>
  </div>`;
  const mainPage = page === logs ? logs : bot;
  return html`<div data-dashboard-shell="true" data-dashboard-page-background="none" className="relative isolate flex h-[100dvh] overflow-hidden overscroll-none">
    ${!mobile && page !== logs && html`<div data-dashboard-sidebar-layout="true" data-dashboard-header-underlay=${collapsed ? undefined : "true"}
      className="relative z-40 shrink-0 overflow-visible" style=${{ width: "var(--layout-sidebar-collapsed-width)" }}>
      <${Sidebar} menuSections=${sections} activePath=${page} onNavigate=${navigate} topbarCollapsed=${collapsed}
        sidebarOpen=${false} mobileMenuOpen=${false} onMobileMenuClose=${() => {}}/>
    </div>`}
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      ${mobile ? html`<${MobilePageHeader} title=${active.title} trailing=${actions} className="px-4 pt-3"/>` : html`
        <header data-dashboard-header="true" data-dashboard-header-collapsed=${collapsed ? "true" : undefined}
          className=${cn("sticky top-0 isolate z-30 min-w-0 shrink-0 overflow-visible", collapsed ? "h-4" : "flex h-[52px] flex-col border-b px-4")}>
          ${collapsed ? html`<div data-dashboard-header-strip="true" className="relative flex h-4 items-center justify-end px-15">
            <button type="button" data-dashboard-topbar-toggle="true" data-topbar-mascot-toggle="true" className="relative h-2 w-24" aria-label="展开顶栏" onClick=${() => setCollapsed(false)}><${TopbarMascot}/></button>
          </div>` : html`<div className="relative z-10 flex h-full min-h-0 items-center gap-2">
            <${Tabs} value=${mainPage} onValueChange=${navigate}>
              <${TabsList} data-dashboard-workspace-tabs="true" aria-label="切换麦麦工作区" className="relative h-9 gap-0.5 border-0 bg-transparent p-1 shadow-none">
                <${TabsTrigger} value=${bot} className="gap-1.5"><${Settings} size=${16}/>麦麦<//>
                <${TabsTrigger} value=${logs} className="gap-1.5"><${FileText} size=${16}/>日志<//>
              <//>
            <//>
            <form role="search" data-dashboard-header-search="true" className="relative ml-3 mr-auto flex min-w-0 flex-1 items-center"
              onSubmit=${event => { event.preventDefault(); setMode("search"); }}>
              <${Input} type="search" aria-label="搜索设置" placeholder="搜索设置 · Ctrl K" value=${search}
                onChange=${event => setSearch(event.target.value)} disabled=${!config}/>
              <button type="submit" aria-label="打开搜索" className="absolute right-1 flex items-center justify-center" disabled=${!config}><${Search} size=${16}/></button>
            </form>
            <span data-dashboard-header-vent="true" aria-hidden="true" className="hidden"/>
            ${actions}
            <${Button} size="icon-sm" variant="ghost" data-dashboard-header-action="true" aria-label=${dark ? "切换到浅色" : "切换到深色"}
              onClick=${() => { document.documentElement.dataset.theme = dark ? "light" : "dark"; }}><${dark ? Sun : Moon}/><//>
            <${Button} size="icon-sm" variant="ghost" data-dashboard-header-action="true" data-dashboard-topbar-collapse-key="true"
              aria-label="收起顶栏" onClick=${() => setCollapsed(true)}><${ChevronsUp}/><//>
          </div>`}
        </header>`}
      <main id="main-content" ref=${main} data-dashboard-main="true" tabIndex=${-1}
        className="relative isolate min-h-0 flex-1 overflow-y-auto overflow-x-hidden overscroll-contain max-lg:pb-[calc(82px+env(safe-area-inset-bottom))]">
        <div data-dashboard-workspace-content="true" className="relative z-10 h-full min-w-0">
          ${error ? html`<${LoadError} error=${error} retry=${refresh}/>` : config ? html`
            <${active.component} config=${config} values=${values} change=${change} nav=${nav} setNav=${setNav}
              changes=${changes} canSave=${canSave} save=${save} saving=${saving} review=${() => setMode("changes")} refresh=${refresh}/>`
            : html`<div className="flex h-64 items-center justify-center"><${ThinkingIllustration}/></div>`}
        </div>
      </main>
    </div>
    ${mobile && html`<div data-mobile-tabbar="true" className="fixed inset-x-4 bottom-0 z-40">
      <nav aria-label="主导航" className="flex items-center gap-2.5">
        <div data-mobile-tabbar-tabs="true" className="relative flex min-w-0 flex-1">
          ${Object.entries(pages).map(([path, item]) => html`<button type="button" key=${path} data-mobile-tab="true"
            data-active=${String(page === path)} aria-label=${item.title} aria-current=${page === path ? "page" : undefined}
            onClick=${() => navigate(path)} className="relative flex min-w-0 flex-1 flex-col items-center justify-center gap-0.5">
            <${item.icon || icons[path]} size=${20}/><span className="truncate">${item.short || item.title}</span>
          </button>`)}
        </div>
        <button type="button" data-mobile-tabbar-search="true" aria-label="搜索设置" disabled=${!config}
          onClick=${() => setMode("search")} className="flex h-[58px] w-[52px] shrink-0 items-center justify-center"><${Search} size=${22}/></button>
      </nav>
    </div>`}
    ${mode && config && html`<${Dialog} open onOpenChange=${open => { if (!open) { setMode(""); setSearch(""); } }}>
      <${DialogContent} aria-describedby=${undefined} onCloseAutoFocus=${event => event.preventDefault()} className="[--dialog-width:36rem]">
        <${DialogTitle}>${mode === "search" ? "搜索设置" : "未保存的修改"}<//>
        <${Command} shouldFilter=${false}>
          ${mode === "search" && html`<${CommandInput} autoFocus value=${search} onValueChange=${setSearch} placeholder="搜索名称、说明或配置键"/>`}
          <${CommandList}>
            <${CommandEmpty}>${mode === "search" ? "没有匹配的设置" : "已撤回全部修改"}<//>
            ${(mode === "changes" ? changes : config.fields.filter(field => {
              const keywords = [field.label, field.hint, field.path, field.section, field.group].join(" ").toLowerCase();
              return words.every(word => keywords.includes(word));
            })).map(field => html`<div key=${field.path} className="flex items-center gap-2">
              <${CommandItem} value=${field.path} className="min-w-0 flex-1 justify-between" onSelect=${() => locate(field)}>
                <span className="min-w-0">
                  <b>${field.label}</b>${invalid.includes(field) && html`<span className="ml-2 text-destructive">需修正</span>`}
                  ${mode === "search" && html`<span className="text-muted-foreground line-clamp-2 text-xs leading-5 [overflow-wrap:anywhere]">${field.hint}</span>`}
                  <code className="block break-all text-xs">${field.path}</code>
                </span>
                <span className="shrink-0 text-xs">${field.section}</span>
              <//>
              ${mode === "changes" && html`<${Button} size="sm" variant="outline" aria-label=${`撤回${field.label}`} onClick=${() => change(field.path, field.value)}><${Undo2}/>撤回<//>`}
            </div>`)}
          <//>
        <//>
      <//>
    <//>`}
    <${Toaster}/>
  </div>`;
}

createRoot(document.getElementById("root")).render(html`<${Layout}/>`);
