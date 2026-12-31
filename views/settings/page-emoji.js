/** 表情包管理：浏览、注册/取消注册、改标签、删除、手动清理。 */
import {
  Badge, Button, EmojiBrowser, Input, MobileEmojiGrid, Search, Select, SelectContent, SelectItem,
  SelectTrigger, SelectValue, SlidersHorizontal, Trash2, cn, html, useEffect, useMediaQuery,
  useMemo, useRef, useState,
} from "./dashboard.js";
import { Editor, LoadError, bridge, confirmAction, notify, when } from "./lib.js";

const states = { adopted: "已注册", discarded: "未注册", banned: "已禁用", missing: "文件缺失", all: "全部" };
const sorts = { record_time: "记录时间", usage_count: "使用次数", last_used_time: "最后使用" };
const pageSizeOptions = [24, 48, 72, 96];
// 图片按哈希缓存 data URL，切页回来不必重新拉一遍。
const imageCache = new Map();
// 原图只在查看大图时取，单独缓存，避免和缩略图混用。
const fullCache = new Map();

function EmojiImage({ item, full = false }) {
  const cache = full ? fullCache : imageCache;
  const { file_hash: hash, file_exists: exists } = item;
  const [src, setSrc] = useState(cache.get(hash));
  const [error, setError] = useState(null);
  const box = useRef(null);
  useEffect(() => {
    if (!exists || src) return;
    let active = true;
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      bridge.apiGet(`emoji/file/${hash}`, full ? { full: 1 } : {}).then(data => {
        if (!active) return;
        cache.set(hash, data.data_url);
        setSrc(data.data_url);
      }).catch(error => { if (active) setError(error); });
    }, { rootMargin: "200px" });
    observer.observe(box.current);
    return () => { active = false; observer.disconnect(); };
  }, [hash, exists, full, src]);
  if (!exists || !src) return html`<span ref=${box} className="text-muted-foreground text-xs">${!exists ? "文件缺失" : error ? error.message : "加载中"}</span>`;
  return html`<img src=${src} alt=${item.filename} draggable=${false}
    className=${full ? "mx-auto max-h-[45vh] max-w-full object-contain" : "h-full w-full object-contain"}/>`;
}

export function EmojiManagementPage({ browserTabs }) {
  const mobile = useMediaQuery("(max-width: 1023.98px)");
  const wide = useMediaQuery("(min-width: 1280px)");
  const [cardSize, setCardSize] = useState("medium");
  const columns = mobile ? 3 : { small: wide ? 8 : 6, medium: wide ? 6 : 4, large: wide ? 4 : 3 }[cardSize];
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(24);
  const [selected, setSelected] = useState(new Set());
  const [search, setSearch] = useState("");
  const [filters, setFilters] = useState({ status: "adopted", format: "all", sortBy: "record_time", sortOrder: "desc" });
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [revision, setRevision] = useState(0);
  const [busy, setBusy] = useState(false);
  const [dialog, setDialog] = useState(null);
  const item = dialog?.item;
  const close = () => setDialog(null);
  const retry = () => setRevision(value => value + 1);
  useEffect(() => {
    let active = true;
    setError(null);
    bridge.apiGet("emoji/list").then(list => {
      if (!active) return;
      const stats = {
        total: list.items.length, adopted: list.registered_count, capacity: list.max_registered,
        discarded: list.items.length - list.registered_count, recent_count: 0, missing: 0, formats: {},
      };
      const since = Date.now() / 1000 - 7 * 86400;
      const items = list.items.map(item => {
        const format = item.filename.match(/\.([^.]+)$/)?.[1].toLowerCase() || "未知";
        if (!item.file_exists) stats.missing++;
        if (item.created_at >= since) stats.recent_count++;
        stats.formats[format] = (stats.formats[format] || 0) + 1;
        return {
          ...item, id: item.file_hash, format, emoji_hash: item.file_hash,
          status: item.is_banned ? "banned" : item.registered ? "adopted" : "discarded", usage_count: item.use_count,
          record_time: item.created_at, last_used_time: item.last_use_at,
          description: [...item.content_tags, ...item.emotion_tags].join("、") || item.filename,
        };
      });
      setData({ items, stats });
    }).catch(error => { if (active) setError(error); });
    return () => { active = false; };
  }, [revision]);
  const stats = data?.stats;
  const filtered = useMemo(() => {
    const keyword = search.trim().toLowerCase();
    const { status, format, sortBy, sortOrder } = filters;
    return (data?.items ?? []).filter(item => {
      if (status === "missing" ? item.file_exists : status !== "all" && status !== item.status) return false;
      if (format !== "all" && item.format !== format) return false;
      return `${item.filename} ${item.description} ${item.file_hash}`.toLowerCase().includes(keyword);
    }).sort((a, b) => (a[sortBy] - b[sortBy]) * (sortOrder === "asc" ? 1 : -1));
  }, [data, filters, search]);
  const total = filtered.length;
  useEffect(() => {
    const last = Math.max(1, Math.ceil(total / pageSize));
    if (page > last) setPage(last);
  }, [total, page, pageSize]);
  const onFilterChange = (key, value) => {
    setPage(1);
    setFilters(prev => ({ ...prev, [key]: value }));
  };
  const onSearchChange = value => { setSearch(value); setPage(1); };
  const onPageSizeChange = size => { setPageSize(size); setPage(1); };
  const onToggleSelect = id => {
    const next = new Set(selected);
    if (next.has(id)) next.delete(id); else next.add(id);
    setSelected(next);
  };
  async function act(action, payload, message) {
    setBusy(true);
    try {
      const result = await bridge.apiPost(`emoji/${action}`, payload);
      if (action === "cleanup") {
        imageCache.clear();
        fullCache.clear();
        message = `清理完成 ${JSON.stringify(result.result)}`;
      } else if (action === "delete") {
        for (const hash of payload.file_hashes) { imageCache.delete(hash); fullCache.delete(hash); }
        message = `已删除 ${result.removed} 张表情包`;
      }
      close();
      setSelected(new Set());
      retry();
      notify(message);
    } catch (error) {
      notify(error.message, true);
    } finally {
      setBusy(false);
    }
  }
  async function remove(item) {
    const hashes = item ? [item.id] : [...selected];
    if (await confirmAction(`删除${item ? item.filename : `选中的 ${hashes.length} 张表情包`}？文件与记录都会移除。`,
      { title: "删除表情包", okText: "删除" })) await act("delete", { file_hashes: hashes });
  }
  async function openCache() {
    try {
      const info = await bridge.apiGet("emoji/stats");
      setDialog({ mode: "cache", info });
    } catch (error) { notify(error.message, true); }
  }
  const toggleBan = item => act("ban", { file_hash: item.id, is_banned: !item.is_banned }, item.is_banned ? "已解除禁用" : "已禁用");
  const toggleRegister = item => item.is_banned ? toggleBan(item) : act("register", { file_hash: item.id, registered: !item.registered }, item.registered ? "已取消注册" : "已注册");
  const edit = item => setDialog({ mode: "edit", item, emotion_tags: item.emotion_tags.join(", "), content_tags: item.content_tags.join(", ") });
  const show = item => setDialog({ mode: "detail", item });
  const grid = {
    emojiList: filtered.slice((page - 1) * pageSize, page * pageSize), total, page, pageSize,
    selectedIds: selected, onPageChange: setPage, onToggleSelect,
    renderThumbnail: item => html`<${EmojiImage} key=${item.id} item=${item}/>`,
  };
  const batchActions = selected.size > 0 && html`<div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
    已选 ${selected.size} 张
    <${Button} size="xs" variant="outline" onClick=${() => setSelected(new Set())}>取消选择<//>
    <${Button} size="xs" variant="destructive" onClick=${() => remove()}><${Trash2}/>批量删除<//>
  </div>`;
  return html`<div className="flex h-full min-h-0 min-w-0 flex-col p-3 pb-4 max-lg:h-auto sm:p-4" inert=${busy}>
    ${!mobile ? html`<${EmojiBrowser} ...${grid} browserTabs=${browserTabs} stats=${stats} filters=${filters} onFilterChange=${onFilterChange}
      cardSize=${cardSize} onCardSizeChange=${setCardSize} columns=${columns} search=${search} onSearchChange=${onSearchChange}
      pageSizeOptions=${pageSizeOptions} onPageSizeChange=${onPageSizeChange} onOpenCache=${openCache} batchActions=${batchActions}
      loading=${!data} error=${error?.message} onRetry=${retry} onEdit=${edit} onViewDetail=${show}
      onRegister=${toggleRegister} onBan=${toggleBan} onDelete=${remove}/>` : html`
      <div className="space-y-4 px-1">
        <div data-mobile-emoji-toolbar="true" className="space-y-3">
          <div className="flex items-center gap-2">
            <div className="relative min-w-0 flex-1">
              <${Search} className="text-muted-foreground absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2"/>
              <${Input} value=${search} onChange=${event => onSearchChange(event.target.value)} placeholder="搜索标签、文件名或哈希..." aria-label="搜索表情包" className="h-10 pl-9"/>
            </div>
            <${Button} variant="outline" size="icon-sm" aria-label="筛选表情包" onClick=${() => setDialog({ mode: "filter" })}><${SlidersHorizontal}/><//>
          </div>
          ${stats && html`<nav aria-label="表情包状态" data-mobile-pill-nav="true" className="-mx-4 flex gap-2 overflow-x-auto overflow-y-hidden px-4 py-1 [scrollbar-width:none]">
            ${Object.entries(states).map(([value, label]) => html`<button key=${value} type="button" aria-pressed=${filters.status === value}
              data-active=${String(filters.status === value)} onClick=${() => onFilterChange("status", value)}
              className=${cn("h-9 shrink-0 rounded-full px-4 text-[15px]", filters.status === value ? "bg-foreground text-background font-semibold" : "bg-card")}>
              ${label} ${value === "adopted" ? `${stats.adopted}/${stats.capacity}` : value === "all" ? stats.total : stats[value]}
            </button>`)}
          </nav>`}
          ${batchActions}
        </div>
        ${error ? html`<${LoadError} error=${error} retry=${retry}/>` : data ? html`<${MobileEmojiGrid} ...${grid} selecting=${selected.size > 0} onOpen=${show} onStartSelecting=${onToggleSelect}/>` : "正在加载表情包…"}
      </div>`}
    ${dialog?.mode === "filter" && html`<${Editor} title="筛选表情包" close=${close} actions=${html`
      <${Button} variant="outline" onClick=${openCache}>缓存维护<//><${Button} onClick=${close}>完成<//>`}>
      <div className="space-y-3">
        ${[["format", "格式", { all: "全部", ...Object.fromEntries(Object.keys(stats?.formats ?? {}).map(key => [key, key.toUpperCase()])) }],
          ["sortBy", "排序字段", sorts], ["sortOrder", "顺序", { desc: "倒序", asc: "正序" }]].map(([key, label, options]) => html`
          <${Select} key=${key} value=${filters[key]} onValueChange=${value => onFilterChange(key, value)}>
            <${SelectTrigger} aria-label=${label}><${SelectValue}/><//>
            <${SelectContent}>${Object.entries(options).map(([id, name]) => html`<${SelectItem} key=${id} value=${id}>${name}<//>`)}<//>
          <//>`)}
      </div>
    <//>`}
    ${dialog?.mode === "cache" && html`<${Editor} title="缓存维护" close=${close} actions=${html`
      <${Button} variant="outline" onClick=${close}>取消<//>
      <${Button} disabled=${busy} onClick=${() => act("cleanup", {})}>清理缓存<//>`}>
      <div className="space-y-2 text-sm">
        <p>自动清理${dialog.info.cleanup_enabled ? "已开启" : "已关闭"} · 已注册 ${dialog.info.registered} / ${dialog.info.max_registered}</p>
        <p>文件保留 ${dialog.info.file_retention_days} 天，无文件记录保留 ${dialog.info.record_retention_days} 天。</p>
        <p>立即按当前保留时间清理缓存文件与记录。</p>
      </div>
    <//>`}
    ${item && html`<${Editor} title=${dialog.mode === "edit" ? "编辑标签" : "表情包详情"} close=${close}
      actions=${dialog.mode === "edit" ? html`
        <${Button} variant="outline" onClick=${close}>取消<//>
        <${Button} disabled=${busy} onClick=${() => {
          const payload = { file_hash: item.id };
          for (const key of ["emotion_tags", "content_tags"]) payload[key] = dialog[key].split(/[,，]/).map(tag => tag.trim()).filter(Boolean);
          act("tags", payload, "标签已更新");
        }}>保存<//>` : html`
        <${Button} disabled=${busy} variant="destructive" onClick=${() => remove(item)}>删除<//>
        <${Button} disabled=${busy} variant="outline" onClick=${() => toggleBan(item)}>${item.is_banned ? "解除禁用" : "禁用"}<//>
        <${Button} disabled=${busy || item.is_banned} variant="outline" onClick=${() => toggleRegister(item)}>${item.registered ? "取消注册" : "注册"}<//>
        <${Button} onClick=${() => edit(item)}>编辑<//>`}>
      <div className="space-y-3 break-all text-sm">
        <${EmojiImage} key=${item.id} item=${item} full/>
        <div><${Badge} variant="outline">${states[item.status]}<//> ${item.vlm_processed && "已处理 · "}${item.filename}</div>
        <p className="text-muted-foreground text-[13px] leading-5">${dialog.mode === "edit"
          ? "情绪标签描述语气，例如开心、无奈；内容标签描述画面，例如猫、挥手。多个标签用逗号隔开。"
          : "取消注册会保留缓存，禁用可阻止继续使用。删除会同时移除图片文件和记录。"}</p>
        ${dialog.mode === "edit" ? [["emotion_tags", "情绪标签"], ["content_tags", "内容标签"]].map(([key, label]) => html`
          <label key=${key} className="block space-y-1">${label}（逗号分隔）
            <${Input} aria-label=${label} value=${dialog[key]} onChange=${event => setDialog({ ...dialog, [key]: event.target.value })}/>
          </label>`) : html`<p>${item.description}</p><p className="text-muted-foreground">用过 ${item.use_count} 次 · 收录 ${when(item.created_at)} · 最后使用 ${when(item.last_use_at)}</p>`}
      </div>
    <//>`}
  </div>`;
}
