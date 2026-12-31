import { createElement } from 'react'
import { initReactI18next } from 'react-i18next'
import htm from 'htm'
import i18next from 'i18next'

import '@/index.css'
import '@/styles/controls.css'
import '@/styles/millennium.css'
import '@/styles/mobile.css'
import '@/styles/surfaces.css'
import '@/styles/data-browser.css'
import '@/styles/data-rows.css'
import '@/styles/workspace.css'
import '@/styles/management.css'
import { installMillenniumIconStyle } from '@/components/ui/millennium-icon-set'
import { applyMillenniumFonts } from '@/lib/theme/millennium-font'
import { applyThemePipeline } from '@/lib/theme/pipeline'
import { DEFAULT_DASHBOARD_STYLE, DEFAULT_DASHBOARD_STYLE_CONFIG } from '@/lib/theme/tokens'
import { fieldHooks } from '@/lib/field-hooks'
import { AliasNamesHook, MultipleReplyStyleHook } from './complexFieldHooks'

export const html = htm.bind(createElement)
export { createRoot } from 'react-dom/client'
export { useState, useEffect, useRef, useMemo, useCallback, useLayoutEffect } from 'react'
export { Activity, ArrowLeft, BookOpenText, BrainCircuit, Check, ChevronDown, ChevronLeft, ChevronRight, ChevronsUp, Copy, Download,
  FileText, History, Maximize, MessageSquareText, Moon, MoreHorizontal, Pin, PinOff,
  RefreshCw, RotateCcw, Save, Search, Settings, SlidersHorizontal, Smile, Sun, Trash2, Undo2, X } from 'lucide-react'
export { cn } from '@/lib/utils'
export { getConfigSearchField, scrollToConfigSearchField } from '@/lib/config-search-navigation'
export { useMediaQuery } from '@/hooks/use-media-query'
export { toast } from '@/hooks/use-toast'
export { Toaster } from '@/components/ui/toaster'
export { Sidebar } from '@/components/layout/Sidebar'
export { MobilePageHeader } from '@/components/layout/MobilePageHeader'
export { TopbarMascot } from '@/components/layout/TopbarMascot'
export { menuSections } from '@/components/layout/constants'
export { ChatScopeFilterPanel } from '@/components/chat-scope-filter-panel'
export { MemoryMiniTabs } from '@/components/memory/MemoryMiniTabs'
export { StatusLight } from '@/components/ui/status-light'
export { DynamicConfigForm } from '@/components/dynamic-form'
export { ChatSettings } from '@/routes/config/bot/ChatSettings'
export { CapabilitySettings } from '@/routes/config/bot/CapabilitySettings'
export { ExpressionReviewer } from '@/components/expression-reviewer'
export { ExpressionReviewLogPanel } from '@/routes/resource/expression/ExpressionReviewLogPanel'
export { ExpressionList } from '@/routes/resource/expression/ExpressionList'
export { JargonList } from '@/routes/resource/jargon/JargonList'
export { EmojiBrowser } from '@/routes/resource/emoji/EmojiBrowser'
export { MobileEmojiGrid } from '@/routes/resource/emoji/MobileEmojiGrid'
export { Button, buttonVariants } from '@/components/ui/button'
export { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
export { DataPanel, PageFrame } from '@/components/ui/surface'
export { DataBrowserLayout, MetricStrip, DataToolbar } from '@/components/ui/data-browser'
export { Checkbox } from '@/components/ui/checkbox'
export { Badge } from '@/components/ui/badge'
export { Input } from '@/components/ui/input'
export { Textarea } from '@/components/ui/textarea'
export { Switch, SwitchField } from '@/components/ui/switch'
export { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
export { DashboardFolderTabBar, DashboardFolderTab, DashboardFolderPanel, DashboardTabBar, DashboardTabTrigger } from '@/components/ui/dashboard-tabs'
export { Dialog, DialogContent, DialogHeader, DialogTitle, DialogBody, DialogFooter } from '@/components/ui/dialog'
export { AlertDialog, AlertDialogContent, AlertDialogTitle, AlertDialogHeader, AlertDialogDescription, AlertDialogAction, AlertDialogCancel, AlertDialogFooter } from '@/components/ui/alert-dialog'
export { Select, SelectContent, SelectTrigger, SelectItem, SelectValue } from '@/components/ui/select'
export { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
export { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger, DropdownMenuItem, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
export { Command, CommandInput, CommandItem, CommandList, CommandEmpty } from '@/components/ui/command'
export { ScrollArea } from '@/components/ui/scroll-area'
export { ThinkingIllustration } from '@/components/ui/thinking-illustration'

import { a11y, dynamicForm, sidebar } from '@/i18n/locales/zh.json'

i18next.use(initReactI18next).init({
  lng: 'zh', resources: { zh: { translation: { a11y, dynamicForm, sidebar } } },
  interpolation: { escapeValue: false },
})
fieldHooks.register('bot.alias_names', AliasNamesHook, 'replace')
fieldHooks.register('personality.multiple_reply_style', MultipleReplyStyleHook, 'replace')
installMillenniumIconStyle()
applyMillenniumFonts('departure', 'default')
const root = document.documentElement
root.dataset.dashboardStyle = DEFAULT_DASHBOARD_STYLE
function applyTheme() {
  const dark = root.dataset.theme === 'dark'
  root.classList.toggle('dark', dark)
  root.classList.toggle('light', !dark)
  applyThemePipeline({
    selectedPreset: dark ? 'dark' : 'light', accentColor: '', styleTokenOverrides: {},
    styleCustomCSS: {}, dashboardStyle: DEFAULT_DASHBOARD_STYLE, styleConfig: DEFAULT_DASHBOARD_STYLE_CONFIG,
  }, dark)
}
applyTheme()
new MutationObserver(applyTheme).observe(root, { attributeFilter: ['data-theme'] })
