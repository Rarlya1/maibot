# MaiBot 插件 Dashboard

插件直接加载 `views/settings/index.html` 和同目录的静态模块。安装和运行插件无需 Node.js。界面使用 [MaiBot 1.4.5](https://github.com/Mai-with-u/MaiBot/releases/) 的 `dashboard` 源码，沿用默认的千禧主题。

`entry.ts` 导出上游组件，`complexFieldHooks.tsx` 取自上游 `src/routes/config/bot/hooks/complexFieldHooks.tsx` 的别名和备用表达风格编辑器。`astrbot.patch` 在构建时适配导航、数值草稿、移动端整页文本编辑、通知和学习页操作。`expression-api.ts` 在构建副本中连接上游 `ExpressionReviewer`、`ExpressionReviewLogPanel` 与宿主审核接口。`views/settings` 下的页面通过 `window.AstrBotPluginView` 读写插件接口。

## 设置说明

字段说明写在 `_conf_schema.json` 的 `hint`。`config-groups.js` 通过 `x-description-display: inline` 交给 `DynamicConfigForm` 展示，标题开关、移动端文本行和自定义列表也读取同一份说明。只改字段文案无需重新构建。

## 重新构建

在插件的 `dashboard` 目录执行。示例使用 Node.js 24、pnpm 9 和 GNU patch。将上游复制到临时目录，避免修改上游依赖与锁文件。

```sh
set -e
upstream=/tmp/maibot-1.4.5/dashboard
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$upstream" "$work/dashboard"
(
  cd "$work/dashboard"
  pnpm install --ignore-workspace --no-frozen-lockfile --ignore-scripts
  pnpm add --ignore-workspace --ignore-scripts --save-exact htm@3.1.1
)
npm run build -- "$work/dashboard"
```

`build.mjs` 复制源码后应用补丁，扫描页面模块中的 Tailwind 类名，将 Departure Mono 字体内嵌到 CSS。组件、补丁或所用样式类变化后需重新生成 `views/settings/dashboard.js` 和 `dashboard.css`。随产物保留上游 AGPL-3.0 许可 `LICENSE.txt`、字体许可 `DepartureMono-OFL.txt` 与依赖许可 `third-party.txt`。
