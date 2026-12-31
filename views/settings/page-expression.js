/** 表达方式管理：人工审核、AI 审核记录与恢复。 */
import { Button, ExpressionList, ExpressionReviewer, ExpressionReviewLogPanel, SwitchField, html, useState } from "./dashboard.js";
import { Editor, bridge, notify, when } from "./lib.js";

function ReviewHistory({ session }) {
  const [rows, setRows] = useState(null);
  async function open() {
    try { setRows((await bridge.apiGet("learning/expressions/reviews", { session_id: session })).items); }
    catch (error) { notify(error.message, true); }
  }
  return html`<${Button} size="sm" variant="outline" onClick=${open}>全部记录<//>
    ${rows && html`<${Editor} title="最近 50 次表达审核" close=${() => setRows(null)}>
      ${!rows.length && "暂无记录"}
      ${rows.map(row => html`<div key=${row.id} className="border-b py-3 text-sm">
        <b>${row.error ? "失败" : row.passed ? "通过" : "拒绝"}</b> · ${row.created_at}
        <p>${row.situation} · ${row.style}</p><p className="text-muted-foreground">${row.error || row.reason}</p>
      </div>`)}
    <//>`}`;
}

function Reviews({ refresh, session }) {
  const [panel, setPanel] = useState(null);
  return html`<${Button} size="sm" variant="outline" onClick=${() => setPanel("review")}>人工审核<//>
    <${Button} size="sm" variant="outline" onClick=${() => setPanel("logs")}>AI 审核记录<//>
    <${ReviewHistory} session=${session}/>
    ${panel === "review" && html`<${ExpressionReviewer} open onOpenChange=${open => !open && setPanel(null)} onReviewed=${refresh}/>`}
    ${panel === "logs" && html`<${Editor} title="审核与恢复" close=${() => setPanel(null)} className="sm:max-w-5xl">
      <div className="h-[70vh]"><${ExpressionReviewLogPanel} onRescued=${refresh}/></div>
    <//>`}`;
}

export const expression = {
  resource: "expressions",
  List: ExpressionList,
  initial: { review_filter: "all" },
  search: "搜索情境或风格",
  hint: "「仅精选」只显示人工选中的表达，不含仅通过模型自检的条目。要限制回复使用的表达，请在设置中开启「仅使用精选表达」。",
  metrics: stats => [
    { label: "总数量", value: stats.total },
    { label: "近 7 天新增", value: `+${stats.recent_7days}`, positive: true },
  ],
  filter: (query, filter) => html`<${Reviews} key="reviews" session=${query.session_id} refresh=${() => filter({ page: query.page })}/><${SwitchField} key="review" controlSize="sm" label="仅精选" aria-description="只显示人工精选的表达，不改变回复设置。"
    checked=${query.review_filter === "user_checked"}
    onCheckedChange=${checked => filter({ review_filter: checked ? "user_checked" : "all" })}/>`,
  batch: (ids, act) => [true, false].map(checked => html`<${Button} key=${checked} size="xs" variant="outline"
    onClick=${() => act("check", { ids, checked }, checked ? "已精选" : "已取消精选")}>${checked ? "批量精选" : "取消精选"}<//>`),
  props: (items, names, query, filter, act, setDetail) => ({
    expressions: items.map(item => ({ ...item, chat_id: item.session_id })),
    chatNameMap: new Map(Object.entries(names)),
    reviewFilter: query.review_filter,
    onReviewFilterChange: review_filter => filter({ review_filter }),
    onDetail: setDetail,
    // 只判 checked 会把 AI 自检过的条目显示成「已精选」。
    onToggleReviewStatus: item => act("check", {
      ids: [item.id], checked: !(item.checked && item.modified_by === "user"),
    }, "已更新"),
  }),
  Detail({ item, names, close }) {
    const status = item.checked && item.modified_by === "user" ? "已精选" : item.modified_by === "ai" ? "AI 自检" : "未精选";
    return html`<${Editor} title="表达方式详情" close=${close}>
      <div className="space-y-3 break-all text-sm">
        <div><b>情境</b><p className="whitespace-pre-wrap">${item.situation}</p></div>
        <div><b>风格</b><p className="whitespace-pre-wrap border-l-2 border-orange-500/80 px-2">${item.style}</p></div>
        <div className="text-muted-foreground">${names[item.session_id]} · ${status} · 权重 ${item.weight} · 用过 ${item.use_count} 次</div>
        <p>${when(item.created_at)}</p>
      </div>
    <//>`;
  },
};
