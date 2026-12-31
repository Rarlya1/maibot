import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription,
  AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, Button, Dialog, DialogBody, DialogContent,
  DialogFooter, DialogHeader, DialogTitle, Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
  createRoot, html, toast,
} from "./dashboard.js";

export const bridge = window.AstrBotPluginView;

/** 时间戳（秒）转本地可读文本。 */
export function when(seconds) {
  if (!seconds) return "—";
  const date = new Date(Number(seconds) * 1000);
  if (Number.isNaN(date.getTime())) return "—";
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function notify(text, isError = false) {
  if (isError) toast({ title: text, variant: "destructive" });
  else toast({ title: text, duration: 2600, className: "pointer-events-none [&_[data-dashboard-toast-close]]:pointer-events-auto" });
}

export function LoadError({ error, retry }) {
  return html`<div className="space-y-3 p-6 text-center" role="alert">
    <p className="text-destructive break-all text-sm">${error.message}</p>
    <${Button} variant="outline" size="sm" onClick=${retry}>重新加载<//>
  </div>`;
}

export function SessionSelect({ names, value, onChange }) {
  return html`<${Select} value=${value || "all"} onValueChange=${id => onChange(id === "all" ? "" : id)}>
    <${SelectTrigger} aria-label="选择会话" className="w-48 max-w-full" controlSize="sm"><${SelectValue}/><//>
    <${SelectContent}>
      <${SelectItem} value="all">全部会话<//>
      ${Object.entries(names).map(([id, name]) => html`<${SelectItem} key=${id} value=${id}>${name}<//>`)}
    <//>
  <//>`;
}

export function Editor({ title, close, children, actions, className }) {
  return html`<${Dialog} open onOpenChange=${open => !open && close()}>
    <${DialogContent} aria-describedby=${undefined} className=${className}>
      <${DialogHeader}><${DialogTitle}>${title}<//><//>
      <${DialogBody}>${children}<//>
      ${actions && html`<${DialogFooter}>${actions}<//>`}
    <//>
  <//>`;
}

/** 宿主 iframe 不允许原生 confirm，取消和 Esc 都返回 false。 */
export function confirmAction(message, { title = "确认操作", okText = "确定", danger = true } = {}) {
  const target = document.body.appendChild(document.createElement("div"));
  const root = createRoot(target);
  return new Promise(resolve => {
    let confirmed = false;
    root.render(html`<${AlertDialog} defaultOpen onOpenChange=${open => {
      if (!open) {
        queueMicrotask(() => { root.unmount(); target.remove(); resolve(confirmed); });
      }
    }}>
      <${AlertDialogContent}>
        <${AlertDialogHeader}>
          <${AlertDialogTitle}>${title}<//>
          <${AlertDialogDescription} className="break-all">${message}<//>
        <//>
        <${AlertDialogFooter}>
          <${AlertDialogCancel}>取消<//>
          <${AlertDialogAction} variant=${danger ? "destructive" : "default"} onClick=${() => { confirmed = true; }}>${okText}<//>
        <//>
      <//>
    <//>`);
  });
}
