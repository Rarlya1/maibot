import { execFileSync } from 'node:child_process'
import { copyFileSync, cpSync, existsSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

if (!process.argv[2]) throw new Error('用法：npm run build -- <MaiBot 1.4.5 Dashboard 工作副本目录>')
const dashboard = resolve(process.argv[2])
const modules = join(dashboard, 'node_modules')
const settings = resolve('../views/settings')
if (!existsSync(join(modules, 'htm'))) throw new Error('请在上游 Dashboard 的工作副本中安装依赖和 htm@3.1.1')
const root = mkdtempSync(join(tmpdir(), 'maibot-dashboard-'))
try {
  const src = join(root, 'src')
  cpSync(join(dashboard, 'src'), src, { recursive: true })
  symlinkSync(modules, join(root, 'node_modules'), 'dir')
  execFileSync('patch', ['-s', '-p1', '-i', resolve('astrbot.patch')], { cwd: src })
  for (const file of ['entry.ts', 'complexFieldHooks.tsx']) copyFileSync(file, join(src, file))
  copyFileSync('expression-api.ts', join(src, 'lib/expression-api.ts'))
  cpSync(settings, join(src, 'settings'), {
    recursive: true, filter: path => path === settings || (path.endsWith('.js') && !path.endsWith('/dashboard.js')),
  })
  const font = 'DepartureMono-Regular.woff2'
  copyFileSync(join(dashboard, 'public/fonts', font), join(src, font))
  for (const file of ['index.css', 'styles/millennium.css']) {
    const path = join(src, file)
    const css = readFileSync(path, 'utf8').replace(/@font-face\s*\{[^}]+\}/g, rule =>
      rule.includes(font) ? rule.replace('/fonts/', '../') : '')
    writeFileSync(path, css)
  }
  const { build } = await import(pathToFileURL(join(modules, 'vite/dist/node/index.js')))
  const { default: tailwindcss } = await import(pathToFileURL(join(modules, '@tailwindcss/vite/dist/index.mjs')))
  await build({
    root, configFile: false, plugins: [tailwindcss()], resolve: { alias: { '@': src } },
    esbuild: { jsx: 'automatic', legalComments: 'inline' }, define: { 'process.env.NODE_ENV': '"production"' },
    build: {
      outDir: settings, emptyOutDir: false, copyPublicDir: false, license: { fileName: 'third-party.txt' },
      lib: { entry: join(src, 'entry.ts'), formats: ['es'], fileName: () => 'dashboard.js', cssFileName: 'dashboard' },
      rollupOptions: { output: { banner: '/*! MaiBot Dashboard 1.4.5 · AGPL-3.0 · see dashboard/README.md */' } },
    },
  })
  copyFileSync(join(dashboard, 'public/fonts/DepartureMono-OFL.txt'), join(settings, 'DepartureMono-OFL.txt'))
  copyFileSync(join(dashboard, 'LICENSE'), join(settings, 'LICENSE.txt'))
} finally {
  rmSync(root, { recursive: true, force: true })
}
