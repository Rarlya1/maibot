/** 黑话管理：按会话筛选、编辑释义、删除。 */
import {
  Badge, Button, JargonList, Select, SelectContent, SelectItem, SelectTrigger, SelectValue, Textarea, html, useState,
} from "./dashboard.js";
import { Editor, confirmAction, when } from "./lib.js";

// 共享只影响释义可见范围，证据仍留在来源会话。
const categories = { total: "总数量", confirmed: "已确认黑话", not_jargon: "无黑话", manual: "手动黑话", complete: "推断完成" };

export const jargon = {
  resource: "jargons",
  List: JargonList,
  initial: { status: "" },
  search: "搜索词条或释义",
  hint: "按会话或判定状态筛选词条。编辑时可以固定释义；设为全局后，所有启用黑话的会话都能使用这条释义。",
  metrics: stats => [
    { label: "总数量", value: stats.total },
    { label: "已确认黑话", value: stats.confirmed, positive: true },
    { label: "推断完成", value: stats.complete },
  ],
  filter: (query, filter, stats) => html`<${Select} key="status" value=${query.status || "total"}
    onValueChange=${value => filter({ status: value === "total" ? "" : value })}>
    <${SelectTrigger} aria-label="黑话分类" controlSize="sm" className="w-40"><${SelectValue}/><//>
    <${SelectContent}>
      ${Object.entries(categories).map(([key, label]) => html`<${SelectItem} key=${key} value=${key}>${label} (${stats?.[key] ?? "—"})<//>`)}
    <//>
  <//>`,
  batch: (ids, act) => [true, false].map(flag => html`<${Button} key=${flag} variant="outline" size="xs"
    onClick=${() => act("status", { ids, is_jargon: flag }, flag ? "已标记为黑话" : "已标记为无黑话")}>
    ${flag ? "标记为黑话" : "标记为无黑话"}
  <//>`),
  props: (items, names, query, filter, act, setDetail) => ({
    jargons: items.map(item => ({
      ...item, created_by: item.created_by.toUpperCase(), chat_names: item.session_ids.map(id => names[id]),
    })),
    onEdit: setDetail,
  }),
  Detail({ item, close, act, busy }) {
    const [meaning, setMeaning] = useState(item.meaning || "");
    const pinned = item.created_by === "MANUAL";
    const payload = { id: item.id, meaning };
    // 固定时把 is_jargon 置真，取消固定只改 created_by，保留原判定。
    const pin = pinned ? { created_by: "ai" } : { created_by: "manual", is_jargon: true };
    return html`<${Editor} title="黑话详情" close=${close} actions=${html`
      <${Button} variant="outline" disabled=${busy || !meaning.trim()} onClick=${async () => {
        if (!item.is_global && !await confirmAction("所有启用黑话的会话都可以使用这条释义，确认公开？", { title: "设为全局黑话", okText: "确认公开" })) return;
        act("update", { ...payload, is_global: !item.is_global }, item.is_global ? "已取消全局共享" : "已全局共享");
      }}>${item.is_global ? "取消全局共享" : "设为全局"}<//>
      <${Button} variant="outline" disabled=${busy || (!pinned && !meaning.trim())}
        onClick=${() => act("update", { ...payload, ...pin }, pinned ? "已取消固定" : "已固定释义")}>${pinned ? "取消固定" : "固定含义"}<//>
      <${Button} variant="outline" onClick=${close}>取消<//>
      <${Button} disabled=${busy} onClick=${() => act("update", payload, "释义已更新")}>保存<//>`}>
      <div className="space-y-3 break-all text-sm">
        <b>${item.content}</b> <${Badge} variant="outline">${item.is_jargon === null ? "未判定" : item.is_legacy_empty_meaning ? "旧数据 · 释义为空" : item.is_jargon ? "是黑话" : "无黑话"}<//>
        <p className="text-muted-foreground">${item.chat_names.join("、")} · 出现 ${item.count} 次 · ${when(item.updated_timestamp)}</p>
        <label>含义<${Textarea} aria-label="释义" value=${meaning} onChange=${event => setMeaning(event.target.value)}/></label>
      </div>
    <//>`;
  },
};
