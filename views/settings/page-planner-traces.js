import {
  ArrowLeft, Badge, BrainCircuit, Button, ChevronLeft, ChevronRight, Copy, DashboardFolderPanel,
  DashboardFolderTab, DashboardFolderTabBar, DataPanel, Download, Input, RefreshCw, ScrollArea,
  StatusLight, Tabs, TabsContent, TabsList, TabsTrigger, Textarea, cn, html, useEffect, useState,
} from "./dashboard.js";
import { Editor, LoadError, SessionSelect, bridge, notify } from "./lib.js";

const roleLabels = { system: "系统", user: "用户", assistant: "麦麦", tool: "工具" };
const componentLabels = { Plain: "文字", Image: "图片", Reply: "引用", At: "提及", Node: "转发", Nodes: "转发" };
const stageGrid = "grid grid-cols-[28px_minmax(0,1fr)_auto] items-center gap-x-3 px-3 py-2 sm:grid-cols-[28px_minmax(0,1fr)_72px_150px_48px]";
const pageSize = 20;

/** 取消息正文的纯文本，忽略结构只留可读内容。 */
function contentText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.map(part => {
      if (part && typeof part === "object" && typeof part.text === "string") return part.text;
      return part && typeof part === "object" ? `[${part.type || "内容"}]` : String(part ?? "");
    }).filter(Boolean).join("\n");
  }
  return content == null ? "" : String(content);
}

/** 折叠区块：默认收起，标题行显示摘要，展开后是等宽正文。 */
function section(title, body, badge, open = false) {
  return html`<details key=${title} open=${open} className="min-w-0 rounded-md border text-sm">
    <summary className="cursor-pointer break-all px-3 py-2 font-medium">${title}
      ${badge && html`<${Badge} variant="outline" className="ml-2 max-w-full whitespace-normal break-all">${badge}<//>`}
    </summary>
    <div className="space-y-2 border-t p-3">${typeof body === "string" ? html`<pre className="whitespace-pre-wrap break-all text-xs leading-relaxed">${body}</pre>` : body}</div>
  </details>`;
}

/** 消息 id 是定位的关键，正文只按文本渲染。 */
function messageBlock(message, index) {
  const text = contentText(message.content);
  return html`<article key=${index} className="space-y-1 border-l-2 border-orange-500/80 px-2">
    <b>${index + 1}. ${roleLabels[message.role] || message.role}</b>
    <pre className="whitespace-pre-wrap break-all text-xs leading-relaxed">${text.trim() ? text.split("\n").map((line, i) => html`
      <span key=${i} className=${cn("block", line.startsWith("消息id：") && "text-primary font-semibold")}>${line || "\n"}</span>`) : "（无正文）"}</pre>
  </article>`;
}

/** 起始工具表与每轮实际提交的工具定义。 */
function toolDefinitions(tools) {
  return tools.map(spec => section(`工具 · ${spec.name}`, [spec.description, JSON.stringify(spec.parameters, null, 2)].join("\n")));
}

/** 结果按调用 ID 关联，单独保留无法配对的历史结果。 */
function toolResultBlock(result, index) {
  const payload = result.result ?? {};
  const flags = [];
  if (payload.pause) flags.push("已暂停");
  if (payload.after_reply) flags.push(`之后 ${payload.after_reply}`);
  return section(`结果 ${index + 1} · ${result.name}`, typeof payload.content === "string" ? payload.content : JSON.stringify(payload, null, 2), flags.join(" · "));
}

export function PlannerPage() {
  const [query, setQuery] = useState({ view: "sessions" });
  const browsing = query.view !== "sessions";
  const [names, setNames] = useState({});
  const [items, setItems] = useState(null);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState("");
  const [page, setPage] = useState(1);
  const [current, setCurrent] = useState(null);
  const [record, setRecord] = useState(null);
  const [detailError, setDetailError] = useState(null);
  const [preview, setPreview] = useState("structured");
  const [copy, setCopy] = useState("");
  const changeRecord = next => {
    if (next && next === current) return;
    setCurrent(next);
    setRecord(null);
    setDetailError(null);
    setPreview("structured");
  };
  const changeSession = session => {
    if (session !== query.session_id) setFilter("");
    setItems(null);
    setError(null);
    changeRecord(null);
    setPage(1);
    setQuery(session === undefined ? { view: "sessions" } : { session_id: session, limit: 500 });
  };
  const refresh = () => changeSession(query.session_id);
  useEffect(() => {
    let active = true;
    bridge.apiGet("planner-traces", query).then(data => {
      if (!active) return;
      setItems(data.items);
      setNames(previous => browsing ? { ...previous, ...data.session_names } : data.session_names);
    }).catch(error => { if (active) setError(error); });
    return () => { active = false; };
  }, [query]);
  useEffect(() => {
    if (!current) return;
    let active = true;
    let timer;
    const load = () => bridge.apiGet(`planner-traces/${encodeURIComponent(current.trace_id)}`).then(data => {
      if (!active) return;
      setRecord(data);
      if (data.status === "running") {
        timer = setTimeout(load, 1500);
      } else if (current.status === "running") {
        setItems(previous => previous.map(item => item.trace_id === data.trace_id
          ? { ...item, status: data.status, summary: data.summary } : item));
      }
    }).catch(error => { if (active) setDetailError(error); });
    load();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [current]);
  const needle = filter.trim().toLowerCase();
  const shown = (items ?? []).filter(item => !needle || names[item.session_id].toLowerCase().includes(needle)
    || (browsing && [item.provider_id, item.summary.outcome, ...item.summary.actions].join(" ").toLowerCase().includes(needle)));
  const totalPages = Math.max(1, Math.ceil(shown.length / pageSize));
  const reload = html`<${Button} size="icon-sm" variant="outline" aria-label="刷新" title="刷新" onClick=${refresh}><${RefreshCw}/><//>`;
  const search = html`<${Input} type="search" className="h-9 min-w-0 flex-1" value=${filter} aria-label=${browsing ? "按动作筛选" : "搜索会话"}
    placeholder=${browsing ? "搜索会话、动作、模型或摘要" : "搜索会话"} onChange=${event => {
      setFilter(event.target.value); setPage(1); changeRecord(null);
    }}/>`;
  let details;
  if (record) {
    const { rounds = [], tools = [], initial_contexts: contexts = [], summary, system_prompt: system } = record;
    const prompt = [system, ...contexts.map(message => `${roleLabels[message.role] || message.role}\n${contentText(message.content)}`),
      ...rounds.map(round => round.request?.prompt)].filter(Boolean).join("\n\n");
    const json = JSON.stringify(record, null, 2);
    const text = preview === "json" ? json : prompt;
    details = html`<${Tabs} value=${preview} onValueChange=${setPreview}>
      <div data-reasoning-panel-header="true" className="flex min-h-10 flex-col gap-1.5 border-b px-3 py-1.5 sm:px-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <strong className="break-all text-sm">${names[record.session_id]} · ${record.timestamp}</strong>
          <div className="flex gap-1">
            <${Button} size="icon-sm" variant="outline" aria-label="复制文本" title="复制文本" disabled=${!text} onClick=${async () => {
              try {
                await navigator.clipboard.writeText(text);
                notify("已复制");
              } catch { setCopy(text); }
            }}><${Copy}/><//>
            <${Button} size="icon-sm" variant="outline" title="导出推理过程" aria-label="导出推理过程" onClick=${() => {
              const link = document.createElement("a");
              link.download = `${record.trace_id}.json`;
              link.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
              link.click();
              setTimeout(() => URL.revokeObjectURL(link.href), 1000);
            }}><${Download}/><//>
          </div>
        </div>
        <div className="text-muted-foreground break-all text-xs">${record.provider_id} · ${summary.outcome} · ${rounds.length} 轮 · 初始 ${tools.length} 个工具</div>
        ${summary.actions.length > 0 && html`<div className="break-all text-xs">动作 ${summary.actions.join("、")}</div>`}
        <${TabsList} className="w-fit">
          <${TabsTrigger} value="structured">结构化<//><${TabsTrigger} value="text">文本<//><${TabsTrigger} value="json">原始 JSON<//>
        <//>
      </div>
      ${preview === "structured" ? html`<div className="space-y-2 p-2 sm:p-3">
        ${section("系统提示词", system)}
        ${section("初始工具定义", toolDefinitions(tools), `${tools.length} 个`)}
        ${section("初始上下文", contexts.map(messageBlock), `${contexts.length} 条`)}
        ${rounds.map((round, index) => {
          const { request = {}, response, tool_calls: calls = [], tool_results: results = [], action_judgment: judgment } = round;
          const waiting = !response && record.status === "running" && index === rounds.length - 1;
          const unmatched = new Set(results);
          const actions = calls.map((call, number) => {
            const result = call.call_id && results.find(entry => entry.call_id === call.call_id);
            if (result) unmatched.delete(result);
            return section(`调用 ${number + 1} · ${call.name}`, html`
              <pre className="whitespace-pre-wrap break-all text-xs">${JSON.stringify(call.arguments, null, 2)}</pre>
              ${result ? toolResultBlock(result, number) : "无对应结果记录"}`, call.call_id);
          });
          return section(`第 ${index + 1} 轮`, html`
            ${judgment && html`<p>动作补全 · ${judgment.action} · 来源 ${judgment.source} ${typeof judgment.duration_ms === "number" && `· ${judgment.duration_ms} ms`}</p>`}
            ${request.system_prompt && request.system_prompt !== system && section("本轮系统提示词", request.system_prompt)}
            ${section("请求上下文", html`<pre className="whitespace-pre-wrap break-all text-xs">${request.prompt || "（无 prompt）"}</pre>
              ${request.contexts?.map(messageBlock)}`, `${request.contexts?.length ?? 0} 条`)}
            ${request.tools && section("请求工具", toolDefinitions(request.tools), `${request.tools.length} 个`)}
            ${!response && html`<p className="text-muted-foreground text-xs">${waiting ? "等待模型响应…" : "本轮未收到模型响应"}</p>`}
            ${response?.content && section("模型输出", response.content)}
            ${round.reply_supplement && section("回复补充编排", JSON.stringify(round.reply_supplement, null, 2))}
            ${response?.reasoning && section("思考过程", String(response.reasoning))}
            ${calls.length > 0 && section(judgment ? "补全后的动作" : "工具调用", actions, `${calls.length} 次`, true)}
            ${unmatched.size > 0 && section("未关联的工具结果", [...unmatched].map(toolResultBlock))}`,
            waiting ? "等待响应" : null, index === 0 || (current.status === "running" && index === rounds.length - 1));
        })}
        ${record.host_stages?.length > 0 && section("AstrBot 交接与发送", record.host_stages.map((step, index) => html`
          <div className="border-b py-2 text-sm" key=${index}>
            <strong>${step.stage}</strong> · ${new Date(step.time * 1000).toLocaleTimeString()}
            <p className="whitespace-pre-wrap break-all">${step.text ?? `${step.messages} 条上下文 · ${step.expressions} 条表达参考`}</p>
            ${step.send_results?.map(item => html`<div key=${item.index} className="mt-1 flex flex-wrap items-center gap-2 text-xs">
              <span className="text-muted-foreground">第 ${item.index + 1} 条 · ${item.components.map(type => componentLabels[type] || type).join(" / ")}</span>
              <${Badge} variant=${item.success ? "outline" : "destructive"}>
                ${!item.success ? "发送失败" : item.message_id ? "平台已受理" : "无平台回执"}
              <//>
              ${item.message_id && html`<code className="break-all">消息 ID：${item.message_id}</code>`}
            </div>`)}
          </div>`), null, true)}
        ${record.notes?.length > 0 && section("备注", record.notes.join("\n"))}
        ${record.reply && section("回复指导", html`<pre className="whitespace-pre-wrap break-all text-xs">${record.reply.reference}</pre>
          ${section("交给回复器的参数", JSON.stringify(record.reply, null, 2))}`, null, true)}
      </div>` : html`<pre className="whitespace-pre-wrap break-all p-3 text-xs leading-relaxed">${text}</pre>`}
    <//>`;
  }
  return html`<${Tabs} value="reasoning" data-log-viewer="true" className="flex h-full min-h-0 flex-col overflow-hidden p-2 sm:p-3 lg:px-4 lg:pt-3 lg:pb-4">
    <div className="shrink-0 max-lg:hidden">
      <${DashboardFolderTabBar} aria-label="日志视图"><${DashboardFolderTab} value="reasoning" icon=${html`<${BrainCircuit}/>`}>推理过程<//><//>
    </div>
    <${DashboardFolderPanel} data-log-viewer-panel="true" className="flex min-h-0 flex-1 flex-col gap-2 overflow-hidden p-2 sm:p-3">
      <${TabsContent} value="reasoning" className="m-0 min-h-0 flex-1 overflow-hidden">
        <div data-reasoning-process="true" className="flex h-full min-h-0 flex-col gap-2 overflow-hidden sm:gap-3">
          ${error ? html`<${LoadError} error=${error} retry=${refresh}/>` : !browsing ? html`
            <div className="flex shrink-0 items-center gap-2">${search}${reload}</div>
            <p className="text-muted-foreground text-[13px] leading-5">选择会话查看每轮决策、工具调用和发送结果。导出文件可能包含聊天原文和个人信息，分享前请检查。</p>
            <${DataPanel} padding="none" role="table" aria-label="推理会话" data-reasoning-stage-table="true" className="min-h-0 flex-1 overflow-auto text-sm">
              <div role="row" data-rows-head="true" className=${stageGrid}>
                <span role="columnheader" aria-label="状态"/><span role="columnheader">会话</span>
                <span role="columnheader" className="text-right max-sm:hidden">记录数</span>
                <span role="columnheader" className="max-sm:hidden">最近一次</span><span role="columnheader" className="sr-only">操作</span>
              </div>
              ${shown.map(item => {
                const recent = item.timestamp_unix > Date.now() / 1000 - 3600;
                return html`<div key=${item.session_id} role="row" data-rows-row="true" data-reasoning-stage-row="true" className=${cn(stageGrid, "relative cursor-pointer")}>
                  <span role="cell"><${StatusLight} status=${recent ? "on" : "off"} glow=${recent} label=${recent ? "一小时内有请求" : "近期无请求"}/></span>
                  <span role="cell" className="min-w-0">
                    <button type="button" onClick=${() => changeSession(item.session_id)}
                      className="flex max-w-full min-w-0 text-left after:absolute after:inset-0">
                      <span className="truncate font-semibold">${names[item.session_id]}</span>
                    </button>
                    <span className="text-muted-foreground block text-xs sm:hidden">${item.count} 条记录 · ${item.timestamp}</span>
                  </span>
                  <span role="cell" className="text-right font-mono max-sm:hidden">${item.count}</span>
                  <span role="cell" className="text-muted-foreground font-mono text-xs max-sm:hidden">${item.timestamp}</span>
                  <span role="cell"><${ChevronRight}/></span>
                </div>`;
              })}
              ${!shown.length && html`<div className="text-muted-foreground px-3 py-10 text-center text-sm">${!items ? "正在加载会话…" : items.length ? "没有符合筛选的会话" : "暂无推理记录"}</div>`}
            <//>` : html`
            <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-hidden lg:grid lg:grid-cols-[340px_minmax(0,1fr)] xl:grid-cols-[380px_minmax(0,1fr)]">
              <div data-reasoning-panel="true" className=${cn("bg-background flex min-h-0 flex-1 flex-col overflow-hidden rounded-md border", current && "max-lg:hidden")}>
                <div data-reasoning-panel-toolbar="true" className="flex shrink-0 flex-col gap-2 border-b p-2">
                  <div className="flex items-center gap-2">
                    <${Button} size="icon-sm" variant="outline" aria-label="返回会话列表" title="返回会话列表" onClick=${() => changeSession()}><${ArrowLeft}/><//>
                    <div className="min-w-0 flex-1"><${SessionSelect} names=${names} value=${query.session_id} onChange=${changeSession}/></div>${reload}
                  </div>
                  ${search}
                </div>
                <${ScrollArea} data-reasoning-screen="true" data-reasoning-list="true" className="min-h-0 flex-1" scrollbars="vertical">
                  <div data-reasoning-list-items="true" className="space-y-1 p-1.5 sm:p-2">
                    ${shown.slice((page - 1) * pageSize, page * pageSize).map(item => html`
                      <button key=${item.trace_id} type="button" data-reasoning-list-item="true" data-active=${current?.trace_id === item.trace_id}
                        onClick=${() => changeRecord(item)} className=${cn("flex w-full min-w-0 flex-col gap-1.5 rounded-md border px-2.5 py-2 text-left text-sm transition-colors sm:gap-2 sm:px-3",
                          current?.trace_id === item.trace_id ? "border-primary bg-primary/10 text-foreground" : "hover:border-border hover:bg-muted/60 border-transparent")}>
                        <span className="flex w-full items-start justify-between gap-2">
                          <span className="min-w-0 truncate font-medium">${names[item.session_id]}</span>
                          <span className="text-muted-foreground shrink-0 text-xs">${item.timestamp}</span>
                        </span>
                        <span className="text-muted-foreground break-all text-xs">${item.provider_id} · ${item.summary.outcome}</span>
                        ${item.summary.actions.length > 0 && html`<span className="line-clamp-2 break-all">${item.summary.actions.join("、")}</span>`}
                      </button>`)}
                    ${!shown.length && html`<div className="text-muted-foreground px-3 py-10 text-center text-sm">${items ? "没有找到推理过程记录" : "正在加载记录…"}</div>`}
                  </div>
                <//>
                <div data-reasoning-panel-footer="true" className="flex h-10 shrink-0 items-center justify-between border-t px-2">
                  <${Button} variant="outline" size="icon-sm" aria-label="上一页" disabled=${page <= 1} onClick=${() => { changeRecord(null); setPage(page - 1); }}><${ChevronLeft}/><//>
                  <div data-reasoning-panel-count="true" className="text-muted-foreground flex min-w-0 flex-1 items-center justify-center gap-3 px-2 text-xs">
                    <span>${shown.length} 条记录</span><span>第 ${page} / ${totalPages} 页</span>
                  </div>
                  <${Button} variant="outline" size="icon-sm" aria-label="下一页" disabled=${page >= totalPages} onClick=${() => { changeRecord(null); setPage(page + 1); }}><${ChevronRight}/><//>
                </div>
              </div>
              <div data-reasoning-panel="true" className=${cn("bg-background flex min-h-0 min-w-0 flex-1 flex-col gap-2 overflow-hidden rounded-md border", !current && "max-lg:hidden")}>
                <${Button} className="lg:hidden" size="sm" variant="outline" onClick=${() => changeRecord(null)}><${ArrowLeft}/>返回记录列表<//>
                <${ScrollArea} key=${current?.trace_id} data-reasoning-screen="true" className="min-h-0 flex-1" scrollbars="vertical">
                  ${detailError ? html`<${LoadError} error=${detailError} retry=${() => changeRecord({ ...current })}/>` : details || html`
                    <div className="text-muted-foreground p-6 text-center text-sm">${current ? "正在加载详情…" : "从记录列表选择一条记录"}</div>`}
                <//>
              </div>
            </div>`}
        </div>
      <//>
    <//>
    ${copy && html`<${Editor} title="浏览器限制剪贴板访问，请手动复制" close=${() => setCopy("")}>
      <${Textarea} aria-label="待复制的文本" readOnly autoFocus onFocus=${event => event.target.select()} value=${copy} className="h-64"/>
    <//>`}
  <//>`;
}
