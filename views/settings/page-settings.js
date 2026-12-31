/** 麦麦设置。基础、聊天、能力使用 Dashboard 的表单和布局，草稿由外层持有。 */
import {
  ArrowLeft, Badge, Button, CapabilitySettings, Card, CardContent, CardHeader, CardTitle, ChatSettings,
  Check, ChevronDown, DashboardFolderPanel, DashboardFolderTabBar, DropdownMenu, DropdownMenuContent,
  DropdownMenuItem, DropdownMenuTrigger, DynamicConfigForm, Input, Maximize, MoreHorizontal, Pin, PinOff,
  Popover, PopoverContent, PopoverTrigger, RefreshCw, RotateCcw, Save, ScrollArea, Search,
  Switch, Tabs, TabsContent, TabsTrigger, Textarea, Undo2, buttonVariants, cn, html,
  scrollToConfigSearchField, useEffect, useRef, useState,
} from "./dashboard.js";
import { Editor } from "./lib.js";

const alternate = ["multiple_probability", "multiple_reply_style"];
const basicPrompts = ["group_chat_prompt", "private_chat_prompts"];
const memoryLabels = {
  memory_enabled: "启用记忆系统", memory_profile_enabled: "启用人物画像",
  memory_heuristic_recall_enabled: "启用启发式记忆",
};

export function BotSettings({ config, values, change, nav, setNav, changes, canSave, save, saving, refresh, review }) {
  const { sections, schemas, byKey } = config;
  const { section, groups, pinned, advanced, scope, dialog, target } = nav;
  const current = sections.find(item => item.title === section);
  const active = groups[section] || current.groups[0];
  const viewport = useRef(null);
  const [editor, setEditor] = useState(null);
  const editorInput = useRef(null);
  const navigate = patch => setNav(prev => ({ ...prev, dialog: null, target: null, ...patch }));
  useEffect(() => {
    if (!target) {
      viewport.current.scrollTop = 0;
      return;
    }
    const frame = requestAnimationFrame(() => {
      const node = scrollToConfigSearchField(target.key);
      node?.querySelector("input, textarea, button")?.focus({ preventScroll: true });
    });
    return () => cancelAnimationFrame(frame);
  }, [section, active, target]);
  function openEditor(field) {
    const value = values[field.path];
    setEditor({ field, text: Array.isArray(value) ? value.join("\n") : value });
  }
  useEffect(() => {
    const onOpen = event => openEditor(byKey.get(event.detail.fieldPath));
    window.addEventListener("astrbot:open-config-text", onOpen);
    return () => window.removeEventListener("astrbot:open-config-text", onOpen);
  }, [byKey, values]);
  useEffect(() => {
    const input = editorInput.current;
    if (!input) return;
    const observer = new ResizeObserver(() => {
      if (document.activeElement !== input) return;
      const caret = input.selectionDirection === "backward" ? input.selectionStart : input.selectionEnd;
      const measure = input.cloneNode(false);
      measure.style.cssText = `position:absolute;visibility:hidden;overflow:hidden;border:0;width:${input.clientWidth}px;height:0;min-height:0`;
      measure.value = input.value.slice(0, caret);
      input.after(measure);
      const bottom = measure.scrollHeight;
      measure.value = "";
      const top = bottom - measure.scrollHeight;
      measure.remove();
      if (top < input.scrollTop) input.scrollTop = top;
      else if (bottom > input.scrollTop + input.clientHeight) input.scrollTop = bottom - input.clientHeight;
    });
    observer.observe(input);
    return () => observer.disconnect();
  }, [editor?.field.path]);

  const canExpand = section !== "基础" && config.fields.some(field => field.section === section && field.advanced);
  const selectSection = title => navigate({ section: title, advanced: advanced || !!sections.find(item => item.title === title).advanced });
  const data = {};
  for (const field of byKey.values()) {
    const value = values[field.path];
    const owner = data[field.owner] ??= {};
    owner[field.name] = field.personas ? String(field.personas.indexOf(value)) : value;
  }
  const update = (key, value) => {
    const field = byKey.get(key);
    change(field.path, field.personas ? field.personas[Number(value)] : value);
  };
  const trailing = {};
  for (const field of byKey.values()) {
    if (field.section !== section || !["list", "text"].includes(field.type)) continue;
    const value = values[field.path];
    trailing[field.key] = html`<div className="flex flex-wrap justify-end gap-2">
      ${field.type === "text" && field.default.trim() && html`<${Button} size="xs" variant="outline"
        disabled=${value === field.default} onClick=${() => change(field.path, field.default)}><${RotateCcw}/>恢复默认<//>`}
      <${Button} size="xs" variant="outline" onClick=${() => openEditor(field)}>
        <${Maximize}/>展开编辑
      <//>
    </div>`;
  }
  const form = (key, fields = schemas[key].fields) => html`<${DynamicConfigForm}
    schema=${{ ...schemas[key], fields }} basePath=${key} values=${data[key]}
    advancedVisible=${advanced} fieldTrailingContent=${trailing} onChange=${(name, value) => update(`${key}.${name}`, value)}/>`;
  const chat = quick => html`<${ChatSettings} schema=${schemas.chat} values=${data.chat} quick=${quick}
    scope=${scope} onScopeChange=${scope => navigate({ scope })} advancedVisible=${advanced}
    openDialog=${dialog} onDialogChange=${dialog => navigate({ dialog })} onChange=${(path, value) => update(`chat.${path.join(".")}`, value)}/>`;
  let body;
  if (section === "基础") {
    const personality = schemas.personality;
    const fields = personality.fields.filter(field => !alternate.includes(field.name) && !basicPrompts.includes(field.name));
    const afterStyle = html`<div className="space-y-3">
      <${Popover} open=${dialog === "alternate"} onOpenChange=${open => navigate({ dialog: open ? "alternate" : null })}>
        <${PopoverTrigger} asChild><${Button} variant="outline" size="sm">备用表达风格<${ChevronDown}/><//><//>
        <${PopoverContent} align="start" className="max-h-[min(24rem,var(--radix-popover-content-available-height))] w-[28rem] max-w-[calc(100vw-2rem)] overflow-y-auto p-3" aria-label="备用表达风格设置">
          ${form("personality", personality.fields.filter(field => alternate.includes(field.name)))}
        <//>
      <//>
      ${form("personality", personality.fields.filter(field => basicPrompts.includes(field.name)))}
    </div>`;
    body = html`<div className="space-y-4">
      <${DynamicConfigForm} schema=${{ fields: [], nested: { personality: { ...personality, uiLabel: "身份与人格", fields } } }}
        values=${data} onChange=${update} sectionColumns=${2} sectionLeadingContent=${{ personality: form("bot") }}
        fieldTrailingContent=${{ ...trailing, "personality.reply_style": html`<div>${trailing["personality.reply_style"]}${afterStyle}</div>` }}/>
      ${chat(true)}
      <${Card}>
        <${CardHeader} className="border-b border-border/50 pb-3"><${CardTitle} className="text-base text-primary">记忆<//><//>
        <${CardContent} className="space-y-3 pt-3">
          ${Object.entries(memoryLabels).map(([name, label]) => {
            const field = config.fields.find(item => item.path === name);
            const schema = schemas[field.owner].fields.find(item => item.name === name);
            return html`<div key=${name}>${form(field.owner, [{ ...schema, label, advanced: false }])}</div>`;
          })}
        <//>
      <//>
    </div>`;
  } else if (section === "聊天") {
    body = html`<div className="space-y-3">
      ${chat(false)}
      <${Button} variant="outline" onClick=${() => navigate({ dialog: "聊天流prompt" })}>聊天流prompt<//>
      ${dialog === "聊天流prompt" && html`<${Editor} title="聊天流prompt" close=${() => navigate({})}>
        ${form("chat", schemas.chat.fields.filter(field => field.name === "chat_prompts"))}<//>`}
    </div>`;
  } else if (section === "能力") {
    body = html`<div className="space-y-3">
      <${CapabilitySettings} schemas=${schemas} values=${data} advancedVisible=${advanced}
        onChange=${(key, path, value) => update(`${key}.${path.join(".")}`, value)}/>
      <${DynamicConfigForm} schema=${{ fields: [], nested: { 注意力漂移: schemas.注意力漂移 } }}
        values=${data} onChange=${update} advancedVisible=${advanced}/>
    </div>`;
  } else {
    const owner = config.fields.find(field => field.group === active).owner;
    const content = schemas[owner].fields.some(field => advanced || !field.advanced) ? form(owner)
      : html`<${Button} variant="outline" onClick=${() => navigate({ advanced: true })}>显示高级设置<//>`;
    body = current.groups.length === 1 ? html`<${Card} className="p-4">${content}<//>`
      : html`<${Tabs} value=${active} onValueChange=${value => navigate({ groups: { ...groups, [section]: value } })}>
        <${DashboardFolderTabBar} data-config-page-folder-tabs="true" data-config-bot-subtab-list="true" aria-label="配置分组" className="justify-start">
          ${current.groups.map(name => html`<${TabsTrigger} key=${name} value=${name}>${name}<//>`)}
        <//>
        <${TabsContent} key=${active} value=${active} className="mt-0"><${DashboardFolderPanel} className="p-4">${content}<//><//>
      <//>`;
  }
  if (editor) {
    return html`<div className="flex h-full min-h-0 flex-col gap-3 p-4 sm:p-6">
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <${Button} variant="outline" size="icon-sm" aria-label="返回设置" onClick=${() => setEditor(null)}><${ArrowLeft}/><//>
          <h1 className="truncate text-lg font-semibold">${editor.field.label}</h1>
        </div>
        <div className="flex shrink-0 flex-wrap items-center justify-end gap-2">
          ${editor.field.type === "text" && editor.field.default.trim() && html`<${Button} size="sm" variant="outline"
            disabled=${editor.text === editor.field.default} onClick=${() => setEditor({ ...editor, text: editor.field.default })}><${RotateCcw}/>恢复默认<//>`}
          <${Button} size="sm" variant="outline" onClick=${() => setEditor(null)}>取消<//>
          <${Button} size="sm" onClick=${() => {
            change(editor.field.path, editor.field.type === "list" ? editor.text.split("\n").map(s => s.trim()).filter(Boolean) : editor.text);
            setEditor(null);
          }}>应用到草稿<//>
        </div>
      </div>
      <p className="text-muted-foreground text-[13px] leading-5 [overflow-wrap:anywhere]">${editor.field.hint}</p>
      <${Card} className="flex min-h-0 flex-1 flex-col overflow-hidden">
        <${CardContent} className="min-h-0 flex-1 p-0">
          <${Textarea} ref=${editorInput} aria-label=${editor.field.label} value=${editor.text} autoResize=${false}
            className="h-full min-h-0 resize-none border-0 p-4 shadow-none focus-visible:ring-0"
            onChange=${event => setEditor({ ...editor, text: event.target.value })}/>
        <//>
      <//>
    </div>`;
  }

  return html`<${ScrollArea} viewportRef=${viewport} className="h-full min-w-0" scrollbars="vertical">
    <div className="max-w-full space-y-2 p-4 sm:p-6">
      <div className="flex min-w-0 flex-col gap-3 pt-2 lg:flex-row lg:items-center">
        <div className="flex w-full min-w-0 items-center gap-3 max-lg:hidden lg:flex-1">
          <${DropdownMenu}>
            <${DropdownMenuTrigger} asChild><${Button} variant="outline" className="shrink-0 gap-2 text-base font-semibold ![background-image:none]" aria-label="选择设置页面">${section}<${ChevronDown}/><//><//>
            <${DropdownMenuContent} align="start" className="flex max-h-[var(--radix-dropdown-menu-content-available-height)] min-w-40 flex-col gap-2 overflow-y-auto p-2 ![background-image:none]">
              ${sections.map(({ title }) => {
                const fixed = pinned.includes(title);
                const label = `${fixed ? "取消钉固" : "钉固"}${title}`;
                return html`<div key=${title} data-dashboard-button="true" data-config-section-menu-row="true"
                  className=${cn(buttonVariants({ variant: "outline" }), "w-full shrink-0 justify-start gap-1 px-2 text-base font-semibold ![background-image:none]")}>
                  <${DropdownMenuItem} asChild onSelect=${event => {
                    event.preventDefault();
                    setNav({ ...nav, pinned: fixed ? pinned.filter(name => name !== title) : [...pinned, title] });
                  }}>
                    <button type="button" aria-label=${label} title=${label} aria-pressed=${fixed} className="flex h-6 w-6 shrink-0 items-center justify-center bg-transparent p-0">
                      <${fixed ? PinOff : Pin} className="h-3.5 w-3.5"/>
                    </button>
                  <//>
                  <${DropdownMenuItem} onSelect=${() => selectSection(title)} className="min-w-0 flex-1 cursor-pointer self-stretch px-1 text-base font-semibold">
                    ${title}${section === title && html`<${Check} className="ml-auto h-4 w-4"/>`}
                  <//>
                </div>`;
              })}
            <//>
          <//>
          ${pinned.length > 0 && html`<div data-config-pinned-tabs-frame="true" className="min-w-0 flex-1 overflow-hidden rounded-md border bg-muted/30 p-1 shadow-inner">
            <nav aria-label="钉固的设置页面" className="flex min-w-0 items-center gap-2 overflow-x-auto px-1 py-0.5">
              ${pinned.map(title => html`<${Button} key=${title} size="sm" aria-pressed=${section === title}
                variant=${section === title ? "secondary" : "outline"} onClick=${() => selectSection(title)}>${title}<//>`)}
            </nav>
          </div>`}
        </div>
        <div className="flex w-full min-w-0 flex-wrap items-center justify-end gap-2 lg:w-auto lg:shrink-0">
          ${canExpand && html`<label className="flex h-9 shrink-0 cursor-pointer items-center gap-2 px-2 text-sm font-semibold">
            <${Switch} id="advanced-settings" checked=${!!advanced} onCheckedChange=${advanced => navigate({ advanced })} aria-label="高级设置" aria-description="只控制高级选项的显示，不会启用或停用其中的功能。"/>高级设置
          </label>`}
          <${Button} variant="outline" size="sm" className="h-9 w-9 px-0" aria-label="刷新" title="刷新" disabled=${saving} onClick=${refresh}><${RefreshCw}/><//>
          <${DropdownMenu}>
            <${DropdownMenuTrigger} asChild><${Button} variant="outline" size="sm" className="h-9 w-9 px-0" aria-label="更多设置" title="更多设置"><${MoreHorizontal}/><//><//>
            <${DropdownMenuContent} align="end" className="w-44">
              <${DropdownMenuItem} disabled=${!canSave} onSelect=${save}><${Save}/>手动保存
                <span className="text-muted-foreground ml-auto text-xs">${saving ? "保存中" : changes.length ? "" : "已保存"}</span><//>
              <${DropdownMenuItem} disabled=${!changes.length} onSelect=${review}><${Undo2}/>查看修改<//>
            <//>
          <//>
        </div>
        <nav aria-label="选择设置页面" data-mobile-pill-nav="true" className="-mx-4 flex gap-2 overflow-x-auto px-4 pb-1 [scrollbar-width:none] lg:hidden">
          ${sections.map(({ title }) => html`<button type="button" key=${title} aria-pressed=${section === title}
            data-active=${String(section === title)} onClick=${() => selectSection(title)}
            className=${cn("h-9 shrink-0 rounded-full px-4 text-[15px]", section === title ? "bg-foreground text-background font-semibold" : "bg-card text-foreground")}>${title}</button>`)}
        </nav>
      </div>
      <p className="text-muted-foreground text-[13px] leading-5">${current.hint}${canExpand && " 高级设置只控制选项显示。"}</p>
      <div key=${section} className="space-y-4 motion-safe:animate-[config-tab-content-enter_180ms_ease-out_both]">${body}</div>
    </div>
  <//>`;
}

/** 提示词在桌面左右分栏，手机列表与编辑器分两级。 */
export function PromptManagement({ config, values, change, nav, setNav, changes, canSave, saving, save }) {
  const [query, setQuery] = useState("");
  const [editing, setEditing] = useState(Boolean(nav.target));
  const { prompts } = config;
  const field = prompts.find(item => item.path === nav.prompt) || prompts[0];
  const value = values[field.path];
  const files = prompts.filter(item => `${item.label} ${item.path} ${item.hint}`.toLowerCase().includes(query.toLowerCase()));
  useEffect(() => {
    if (nav.target) {
      setEditing(true);
      setQuery("");
      const frame = requestAnimationFrame(() => {
        scrollToConfigSearchField(nav.target.path)?.querySelector("textarea")?.focus({ preventScroll: true });
      });
      return () => cancelAnimationFrame(frame);
    }
  }, [nav.target]);
  return html`<div className="flex h-full min-h-0 flex-col gap-3 p-4 sm:p-6">
    <div className="flex items-center justify-between gap-3 max-lg:hidden">
      <h1 className="text-2xl font-bold">Prompt管理</h1>
      <${Button} size="sm" disabled=${!canSave} onClick=${save}>
        <${Save}/>${saving ? "保存中" : changes.length ? "保存修改" : "已保存"}
      <//>
    </div>
    <div className="grid min-h-0 flex-1 grid-rows-1 gap-3 lg:grid-cols-[18rem_minmax(0,1fr)] lg:gap-4">
      <${Card} className=${cn("flex min-h-0 flex-col overflow-hidden", editing && "max-lg:hidden")}>
        <${CardHeader} className="p-3 sm:p-6 sm:pb-3">
          <div className="flex items-center gap-2">
            <span className="text-4xl font-bold">${files.length}</span>
            <div className="relative min-w-0 flex-1">
              <${Search} className="absolute left-2 top-2.5 h-4 w-4"/>
              <${Input} className="pl-8" placeholder="搜索名称或说明" aria-label="搜索提示词" value=${query} onChange=${event => setQuery(event.target.value)}/>
            </div>
          </div>
        <//>
        <${ScrollArea} className="min-h-0 flex-1" scrollbars="vertical">
          <div className="space-y-1 px-3 pb-4">
            ${files.map(item => html`<button key=${item.path} type="button" aria-pressed=${item === field}
              className=${cn("w-full rounded-md px-3 py-2 text-left text-sm hover:bg-accent", item === field ? "bg-accent text-accent-foreground" : "text-muted-foreground")}
              onClick=${() => { setEditing(true); setNav({ ...nav, prompt: item.path, target: null }); }}>
              <div className="flex items-center gap-2"><span className="truncate font-medium">${item.label}</span>
              ${values[item.path] !== item.default && html`<${Badge} variant="outline">已覆盖<//>`}</div>
              <div className="truncate text-xs">${item.path.slice(7)}.prompt</div>
            </button>`)}
            ${!files.length && html`<p className="p-4 text-center text-sm">没有匹配的提示词</p>`}
          </div>
        <//>
      <//>
      <${Card} key=${field.path} data-config-field-path=${field.path} className=${cn("flex min-h-0 flex-col overflow-hidden", !editing && "max-lg:hidden")}>
        <${CardHeader} className="gap-2 p-3 sm:p-6 sm:pb-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <${Button} variant="outline" size="icon-sm" className="lg:hidden" aria-label="返回提示词列表" onClick=${() => setEditing(false)}><${ArrowLeft}/><//>
            <${CardTitle} className="text-sm">${field.label}<//>
            <${Button} size="sm" variant="outline" disabled=${value === field.default} onClick=${() => change(field.path, field.default)}><${RotateCcw}/>恢复默认<//>
          </div>
          <p className="text-muted-foreground break-all text-xs">${field.hint}</p>
        <//>
        <${CardContent} className="min-h-0 flex-1">
          <${Textarea} value=${value} aria-label=${field.label} autoResize=${false} spellCheck=${false}
            className="h-full resize-none font-mono text-sm" onChange=${event => change(field.path, event.target.value)}/>
        <//>
      <//>
    </div>
  </div>`;
}
