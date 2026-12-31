import { ChevronDown, Plus, Trash2 } from 'lucide-react'

import { fieldTitleClassName } from '@/components/dynamic-form/fieldStyle'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Textarea } from '@/components/ui/textarea'
import type { FieldHookComponent } from '@/lib/field-hooks'

interface StringListHookOptions {
  addLabel: string
  borderless?: boolean
  emptyText: string
  label: string
  multiline?: boolean
  placeholder?: string
}

function createStringListHook(options: StringListHookOptions): FieldHookComponent {
  return ({ onChange, schema, value }) => {
    const items = Array.isArray(value) ? value.map((item) => String(item ?? '')) : []

    const updateItems = (nextItems: string[]) => {
      onChange?.(nextItems)
    }

    const addItem = () => {
      updateItems([...items, ''])
    }

    const removeItem = (itemIndex: number) => {
      updateItems(items.filter((_, index) => index !== itemIndex))
    }

    const updateItem = (itemIndex: number, nextValue: string) => {
      updateItems(items.map((item, index) => (index === itemIndex ? nextValue : item)))
    }

    const InputComponent = options.multiline ? Textarea : Input

    return (
      <div className="space-y-3">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <Label className={fieldTitleClassName(schema, 'text-[15px] leading-6')}>
            {options.label}
          </Label>
          <Button type="button" size="sm" variant="outline" onClick={addItem}>
            <Plus className="mr-2 h-4 w-4" />
            {options.addLabel}
          </Button>
        </div>

        {schema && 'description' in schema && (
          <p className="text-[13px] leading-5 text-muted-foreground">{schema.description}</p>
        )}
        {items.length === 0 ? (
          <div className="rounded-md border border-dashed bg-muted/30 px-4 py-5 text-center text-sm text-muted-foreground">
            {options.emptyText}
          </div>
        ) : (
          <div className="space-y-2">
            {items.map((item, itemIndex) => (
              <div
                key={itemIndex}
                className={`grid grid-cols-[minmax(0,1fr)_2.5rem] items-start gap-2${options.borderless ? '' : ' rounded-md border bg-muted/20 p-3'}`}
              >
                <InputComponent
                  value={item}
                  aria-label={`${options.label} ${itemIndex + 1}`}
                  placeholder={options.placeholder}
                  onChange={(event) => updateItem(itemIndex, event.target.value)}
                  {...(options.multiline ? { rows: 2 } : {})}
                />
                <div className="flex items-start justify-end">
                  <Button
                    type="button"
                    size="icon"
                    variant="ghost"
                    aria-label={`删除${options.label} ${itemIndex + 1}`}
                    onClick={() => removeItem(itemIndex)}
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    )
  }
}

const AliasNamesEditor = createStringListHook({
  addLabel: '添加别名',
  borderless: true,
  emptyText: '暂无别名。',
  label: '别名',
  placeholder: '小麦',
})

export const AliasNamesHook: FieldHookComponent = (props) => {
  const aliasCount = Array.isArray(props.value) ? props.value.length : 0

  return (
    <div className="space-y-1.5">
      <Label className={fieldTitleClassName(props.schema, 'block text-[15px] leading-6')}>
        别名
      </Label>
      {props.schema && 'description' in props.schema && (
        <p className="text-[13px] leading-5 text-muted-foreground">{props.schema.description}</p>
      )}
      <Popover>
        <PopoverTrigger asChild>
          <Button type="button" variant="outline" className="flex w-full items-center gap-2">
            {aliasCount > 0 ? `${aliasCount} 个别名` : '添加别名'}
            <ChevronDown className="h-4 w-4 shrink-0" />
          </Button>
        </PopoverTrigger>
        <PopoverContent
          align="end"
          className="max-h-[min(24rem,var(--radix-popover-content-available-height))] w-96 max-w-[calc(100vw-2rem)] overflow-y-auto"
          aria-label="别名列表"
        >
          <AliasNamesEditor {...props} schema={undefined} />
        </PopoverContent>
      </Popover>
    </div>
  )
}

export const MultipleReplyStyleHook = createStringListHook({
  addLabel: '添加表达风格',
  borderless: true,
  emptyText: '暂无备用表达风格。',
  label: '备用表达风格',
  multiline: true,
  placeholder: '输入一种备用表达风格',
})
