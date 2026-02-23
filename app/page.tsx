'use client'

import React, { useState, useEffect, useRef, useCallback } from 'react'
import { callAIAgent, extractText } from '@/lib/aiAgent'
import type { AIAgentResponse } from '@/lib/aiAgent'
import { uploadAndTrainDocument, getDocuments, deleteDocuments } from '@/lib/ragKnowledgeBase'
import type { RAGDocument } from '@/lib/ragKnowledgeBase'
import { cn, generateUUID } from '@/lib/utils'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription, DialogFooter } from '@/components/ui/dialog'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Progress } from '@/components/ui/progress'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { FiSend, FiUpload, FiFile, FiTrash2, FiChevronDown, FiChevronRight, FiX, FiMenu, FiPlus, FiMessageSquare, FiSearch, FiAlertCircle, FiCheckCircle, FiClock, FiRefreshCw } from 'react-icons/fi'

const AGENT_ID = '699c792318ce69090cab72df'
const RAG_ID = '699c790db45a5c2df18d5621'

// ---- Types ----

interface Citation {
  page: string
  section: string
  excerpt: string
}

interface ParsedResponse {
  text: string
  citations: Citation[]
  summaryType: string
}

interface ChatMessage {
  id: string
  role: 'user' | 'agent'
  content: string
  citations: Citation[]
  summaryType: string
  timestamp: string
  isError?: boolean
}

// ---- Helpers ----

function parseAgentResponse(result: AIAgentResponse): ParsedResponse {
  if (!result.success) {
    return { text: result.error || 'Something went wrong. Please try again.', citations: [], summaryType: 'error' }
  }

  const data = result.response?.result

  let text = ''
  let citations: Citation[] = []
  let summaryType = 'qa'

  if (data && typeof data === 'object') {
    text = data.response || data.text || data.message || data.content || data.answer || ''
    citations = Array.isArray(data.citations) ? data.citations : []
    summaryType = data.summary_type || data.summaryType || 'qa'
  }

  if (!text) {
    text = extractText(result.response) || result.response?.message || 'No response received.'
  }

  if (typeof text === 'object') {
    try { text = JSON.stringify(text) } catch { text = String(text) }
  }

  return { text, citations, summaryType }
}

function formatInline(text: string): React.ReactNode {
  const parts: React.ReactNode[] = []
  let remaining = text
  let keyIdx = 0

  while (remaining.length > 0) {
    const boldMatch = remaining.match(/\*\*(.*?)\*\*/)
    const codeMatch = remaining.match(/`(.*?)`/)
    const linkMatch = remaining.match(/\[(.*?)\]\((.*?)\)/)

    const candidates = [
      boldMatch ? { type: 'bold', match: boldMatch, idx: boldMatch.index ?? Infinity } : null,
      codeMatch ? { type: 'code', match: codeMatch, idx: codeMatch.index ?? Infinity } : null,
      linkMatch ? { type: 'link', match: linkMatch, idx: linkMatch.index ?? Infinity } : null,
    ].filter(Boolean) as { type: string; match: RegExpMatchArray; idx: number }[]

    if (candidates.length === 0) {
      parts.push(remaining)
      break
    }

    candidates.sort((a, b) => a.idx - b.idx)
    const first = candidates[0]

    if (first.idx > 0) {
      parts.push(remaining.slice(0, first.idx))
    }

    if (first.type === 'bold') {
      parts.push(<strong key={keyIdx++} className="font-semibold">{first.match[1]}</strong>)
    } else if (first.type === 'code') {
      parts.push(<code key={keyIdx++} className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 text-xs font-mono">{first.match[1]}</code>)
    } else if (first.type === 'link') {
      parts.push(<a key={keyIdx++} href={first.match[2]} target="_blank" rel="noopener noreferrer" className="text-blue-600 underline hover:text-blue-800">{first.match[1]}</a>)
    }

    remaining = remaining.slice(first.idx + first.match[0].length)
  }

  return parts.length === 1 && typeof parts[0] === 'string' ? parts[0] : <>{parts}</>
}

function renderMarkdown(text: string) {
  if (!text) return null

  const lines = text.split('\n')
  const elements: React.ReactNode[] = []
  let tableLines: string[] = []
  let inTable = false

  const flushTable = (keyBase: number) => {
    if (tableLines.length < 2) {
      tableLines.forEach((l, ti) => {
        elements.push(<p key={`${keyBase}-tl-${ti}`} className="text-sm leading-relaxed text-slate-700">{formatInline(l)}</p>)
      })
      tableLines = []
      return
    }

    const rows = tableLines.filter(l => !l.match(/^\|[\s\-:|]+\|$/))
    const headerRow = rows[0]
    const bodyRows = rows.slice(1)

    const parseCells = (row: string) =>
      row.split('|').map(c => c.trim()).filter(Boolean)

    const headers = parseCells(headerRow || '')

    elements.push(
      <div key={`${keyBase}-table`} className="overflow-x-auto my-3 rounded-lg border border-slate-200">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50 border-b border-slate-200">
              {headers.map((h, hi) => (
                <th key={hi} className="px-3 py-2 text-left font-medium text-slate-600 text-xs">{formatInline(h)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {bodyRows.map((row, ri) => {
              const cells = parseCells(row)
              return (
                <tr key={ri} className="border-b border-slate-100 last:border-0">
                  {cells.map((c, ci) => (
                    <td key={ci} className="px-3 py-2 text-slate-700 text-xs">{formatInline(c)}</td>
                  ))}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    )
    tableLines = []
  }

  lines.forEach((line, i) => {
    const trimmed = line.trim()

    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      if (!inTable) inTable = true
      tableLines.push(trimmed)
      return
    } else if (inTable) {
      inTable = false
      flushTable(i)
    }

    if (trimmed.startsWith('#### ')) {
      elements.push(<h5 key={i} className="font-semibold text-xs mt-3 mb-1 text-slate-600 uppercase tracking-wide">{trimmed.slice(5)}</h5>)
    } else if (trimmed.startsWith('### ')) {
      elements.push(<h4 key={i} className="font-semibold text-sm mt-4 mb-1 text-slate-800">{formatInline(trimmed.slice(4))}</h4>)
    } else if (trimmed.startsWith('## ')) {
      elements.push(<h3 key={i} className="font-semibold text-base mt-4 mb-2 text-slate-900">{formatInline(trimmed.slice(3))}</h3>)
    } else if (trimmed.startsWith('# ')) {
      elements.push(<h2 key={i} className="font-bold text-lg mt-5 mb-2 text-slate-900">{formatInline(trimmed.slice(2))}</h2>)
    } else if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      elements.push(<li key={i} className="ml-5 list-disc text-sm leading-relaxed text-slate-700">{formatInline(trimmed.slice(2))}</li>)
    } else if (/^\d+\.\s/.test(trimmed)) {
      elements.push(<li key={i} className="ml-5 list-decimal text-sm leading-relaxed text-slate-700">{formatInline(trimmed.replace(/^\d+\.\s/, ''))}</li>)
    } else if (trimmed === '---' || trimmed === '***') {
      elements.push(<hr key={i} className="my-3 border-slate-200" />)
    } else if (!trimmed) {
      elements.push(<div key={i} className="h-2" />)
    } else {
      elements.push(<p key={i} className="text-sm leading-relaxed text-slate-700">{formatInline(trimmed)}</p>)
    }
  })

  if (inTable) flushTable(lines.length)

  return <div className="space-y-1">{elements}</div>
}

function getTimeString(): string {
  const now = new Date()
  return now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

function getSummaryBadge(type: string): { label: string; className: string } {
  const map: Record<string, { label: string; className: string }> = {
    summary: { label: 'Summary', className: 'bg-emerald-100 text-emerald-700 border-0' },
    statistics: { label: 'Statistics', className: 'bg-blue-100 text-blue-700 border-0' },
    trend: { label: 'Trend Analysis', className: 'bg-purple-100 text-purple-700 border-0' },
    comparison: { label: 'Comparison', className: 'bg-amber-100 text-amber-700 border-0' },
    qa: { label: 'Q&A', className: 'bg-slate-100 text-slate-600 border-0' },
    error: { label: 'Error', className: 'bg-red-100 text-red-700 border-0' },
  }
  return map[type] || map.qa
}

// Sample data
const SAMPLE_MESSAGES: ChatMessage[] = [
  {
    id: 's1',
    role: 'user',
    content: 'Summarize the Q3 2024 financial report',
    citations: [],
    summaryType: '',
    timestamp: '10:30 AM',
  },
  {
    id: 's2',
    role: 'agent',
    content: '## Q3 2024 Financial Summary\n\nThe company reported **strong performance** in Q3 2024 with the following key highlights:\n\n### Revenue\n- Total revenue: **$2.4B** (up 12% YoY)\n- Subscription revenue grew by **18%** to $1.8B\n- Services revenue: $600M (flat)\n\n### Profitability\n| Metric | Q3 2024 | Q3 2023 | Change |\n| --- | --- | --- | --- |\n| Gross Margin | 72.5% | 69.8% | +2.7pp |\n| Operating Income | $485M | $392M | +23.7% |\n| Net Income | $380M | $310M | +22.6% |\n\n### Key Takeaways\n1. Cloud segment continues to be the primary growth driver\n2. Operating expenses were well-managed with 15% improvement in efficiency\n3. Free cash flow increased to **$520M**, supporting continued investment\n\nThe outlook for Q4 remains positive with projected revenue of $2.5-2.6B.',
    citations: [
      { page: '3', section: 'Financial Highlights', excerpt: 'Total revenue for Q3 2024 reached $2.4 billion, representing a 12% increase year-over-year driven primarily by subscription growth.' },
      { page: '7', section: 'Profitability Analysis', excerpt: 'Gross margins expanded to 72.5% reflecting improved operational efficiency and favorable product mix shift toward higher-margin cloud services.' },
      { page: '12', section: 'Forward Guidance', excerpt: 'Management projects Q4 2024 revenue in the range of $2.5-2.6 billion, supported by strong pipeline and seasonal tailwinds.' },
    ],
    summaryType: 'summary',
    timestamp: '10:31 AM',
  },
  {
    id: 's3',
    role: 'user',
    content: 'What are the key risk factors mentioned?',
    citations: [],
    summaryType: '',
    timestamp: '10:33 AM',
  },
  {
    id: 's4',
    role: 'agent',
    content: '## Key Risk Factors\n\nThe report identifies several critical risk factors:\n\n### Market Risks\n- **Currency fluctuation** exposure across 40+ markets\n- Increased competition from emerging cloud-native vendors\n- Potential regulatory changes in EU data sovereignty\n\n### Operational Risks\n- Supply chain dependencies on 3 primary semiconductor suppliers\n- Cybersecurity threats requiring ongoing investment\n- Talent retention in competitive tech labor market\n\n### Financial Risks\n- Rising interest rates impacting debt servicing costs\n- Customer concentration: top 10 clients represent **28%** of revenue\n- Deferred revenue recognition timing uncertainties',
    citations: [
      { page: '18', section: 'Risk Factors', excerpt: 'The company operates in over 40 countries, exposing it to significant currency fluctuation risks that could impact reported earnings by up to 3-5%.' },
      { page: '20', section: 'Operational Risks', excerpt: 'Our supply chain relies primarily on three semiconductor suppliers. Any disruption could materially affect product delivery timelines.' },
    ],
    summaryType: 'qa',
    timestamp: '10:34 AM',
  },
]

const SAMPLE_DOCUMENTS: RAGDocument[] = [
  { fileName: 'Q3_2024_Financial_Report.pdf', fileType: 'pdf', status: 'active', uploadedAt: '2024-10-15' },
  { fileName: 'Annual_Strategy_Review.pdf', fileType: 'pdf', status: 'active', uploadedAt: '2024-10-12' },
  { fileName: 'Board_Meeting_Notes.docx', fileType: 'docx', status: 'processing', uploadedAt: '2024-10-16' },
]

// ---- ErrorBoundary ----

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { hasError: boolean; error: string }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false, error: '' }
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error: error.message }
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-background text-foreground">
          <div className="text-center p-8 max-w-md">
            <h2 className="text-xl font-semibold mb-2">Something went wrong</h2>
            <p className="text-muted-foreground mb-4 text-sm">{this.state.error}</p>
            <button onClick={() => this.setState({ hasError: false, error: '' })} className="px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm">
              Try again
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

// ---- Sub Components ----

function CitationAccordion({ citations }: { citations: Citation[] }) {
  const [openIdx, setOpenIdx] = useState<number | null>(null)

  if (!Array.isArray(citations) || citations.length === 0) return null

  return (
    <div className="mt-4 space-y-1.5">
      <p className="text-[10px] font-medium text-slate-400 uppercase tracking-wider mb-2 flex items-center gap-1">
        <FiSearch className="w-3 h-3" />
        Sources ({citations.length})
      </p>
      {citations.map((cit, idx) => (
        <Collapsible key={idx} open={openIdx === idx} onOpenChange={(open) => setOpenIdx(open ? idx : null)}>
          <CollapsibleTrigger asChild>
            <button className="flex items-center w-full text-left px-3 py-2 rounded-lg bg-slate-50/80 hover:bg-slate-100 transition-colors text-xs gap-2">
              {openIdx === idx ? <FiChevronDown className="w-3 h-3 text-slate-400 shrink-0" /> : <FiChevronRight className="w-3 h-3 text-slate-400 shrink-0" />}
              <Badge variant="secondary" className="text-[10px] px-1.5 py-0 bg-blue-50 text-blue-600 border-0 shrink-0">
                p.{cit?.page ?? '?'}
              </Badge>
              <span className="text-slate-600 font-medium truncate">{cit?.section ?? 'Source'}</span>
            </button>
          </CollapsibleTrigger>
          <CollapsibleContent>
            <div className="px-3 py-2.5 ml-5 mt-1 text-xs text-slate-600 leading-relaxed bg-white rounded-lg border border-slate-100">
              &ldquo;{cit?.excerpt ?? 'No excerpt available.'}&rdquo;
            </div>
          </CollapsibleContent>
        </Collapsible>
      ))}
    </div>
  )
}

function LoadingSkeleton() {
  return (
    <div className="flex justify-start">
      <div className="max-w-[85%] w-full">
        <div className="backdrop-blur-[16px] bg-white/75 border border-white/[0.18] rounded-xl rounded-tl-sm px-5 py-4 shadow-md">
          <div className="flex items-center gap-2 mb-3">
            <div className="w-6 h-6 rounded-full bg-blue-50 flex items-center justify-center">
              <FiMessageSquare className="w-3 h-3 text-blue-400" />
            </div>
            <Skeleton className="h-3 w-20" />
          </div>
          <div className="space-y-2.5">
            <Skeleton className="h-3 w-full" />
            <Skeleton className="h-3 w-[92%]" />
            <Skeleton className="h-3 w-[78%]" />
            <Skeleton className="h-3 w-[65%]" />
          </div>
          <div className="mt-4 space-y-1.5">
            <Skeleton className="h-2.5 w-16" />
            <Skeleton className="h-8 w-full rounded-lg" />
          </div>
        </div>
      </div>
    </div>
  )
}

function UserMessage({ msg }: { msg: ChatMessage }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[75%]">
        <div className="bg-slate-800 text-white rounded-xl rounded-tr-sm px-4 py-3 shadow-md">
          <p className="text-sm leading-relaxed">{msg.content}</p>
        </div>
        <p className="text-[10px] text-slate-400 mt-1 text-right">{msg.timestamp}</p>
      </div>
    </div>
  )
}

function AgentMessage({ msg }: { msg: ChatMessage }) {
  const badge = getSummaryBadge(msg.summaryType)

  return (
    <div className="flex justify-start">
      <div className="max-w-[85%]">
        <div className={cn("backdrop-blur-[16px] bg-white/75 border border-white/[0.18] rounded-xl rounded-tl-sm px-5 py-4 shadow-md", msg.isError && "border-red-200/60 bg-red-50/60")}>
          <div className="flex items-center gap-2 mb-3">
            <div className={cn("w-6 h-6 rounded-full flex items-center justify-center shrink-0", msg.isError ? "bg-red-50" : "bg-blue-50")}>
              {msg.isError ? <FiAlertCircle className="w-3 h-3 text-red-500" /> : <FiMessageSquare className="w-3 h-3 text-blue-500" />}
            </div>
            <span className="text-xs font-medium text-slate-500">DocuAnalyst</span>
            {msg.summaryType && msg.summaryType !== 'error' && (
              <Badge className={cn("text-[10px] px-1.5 py-0", badge.className)}>{badge.label}</Badge>
            )}
          </div>
          <div>{renderMarkdown(msg.content)}</div>
          <CitationAccordion citations={msg.citations} />
        </div>
        <p className="text-[10px] text-slate-400 mt-1">{msg.timestamp}</p>
      </div>
    </div>
  )
}

function UploadDropzone({ onUpload, uploading, uploadProgress }: { onUpload: (files: FileList) => void; uploading: boolean; uploadProgress: number }) {
  const [dragOver, setDragOver] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onUpload(e.dataTransfer.files)
    }
  }, [onUpload])

  return (
    <div
      className={cn("border-2 border-dashed rounded-xl p-4 text-center transition-all cursor-pointer", dragOver ? "border-blue-400 bg-blue-50/50" : "border-slate-200 hover:border-slate-300 hover:bg-slate-50/50")}
      onDrop={handleDrop}
      onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
      onDragLeave={() => setDragOver(false)}
      onClick={() => fileInputRef.current?.click()}
    >
      <input
        ref={fileInputRef}
        type="file"
        className="hidden"
        accept=".pdf,.docx,.txt"
        multiple
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onUpload(e.target.files)
            e.target.value = ''
          }
        }}
      />
      {uploading ? (
        <div className="space-y-2">
          <FiRefreshCw className="w-5 h-5 mx-auto text-blue-500 animate-spin" />
          <p className="text-xs text-slate-500 font-medium">Uploading & training...</p>
          <Progress value={uploadProgress} className="h-1.5" />
        </div>
      ) : (
        <>
          <FiUpload className="w-5 h-5 mx-auto text-slate-400 mb-2" />
          <p className="text-xs text-slate-500 font-medium">Drop files here or click to browse</p>
          <p className="text-[10px] text-slate-400 mt-1">PDF, DOCX, TXT supported</p>
        </>
      )}
    </div>
  )
}

function DocumentCard({ doc, onDelete, deleting }: { doc: RAGDocument; onDelete: (name: string) => void; deleting: boolean }) {
  const statusConfig: Record<string, { icon: React.ReactNode; cls: string; label: string }> = {
    active: { icon: <FiCheckCircle className="w-3 h-3" />, cls: 'bg-emerald-50 text-emerald-600 border-0', label: 'Ready' },
    processing: { icon: <FiClock className="w-3 h-3" />, cls: 'bg-amber-50 text-amber-600 border-0', label: 'Processing' },
    failed: { icon: <FiAlertCircle className="w-3 h-3" />, cls: 'bg-red-50 text-red-600 border-0', label: 'Error' },
  }
  const st = statusConfig[doc?.status ?? 'active'] ?? statusConfig.active
  const ext = (doc?.fileType ?? 'pdf').toUpperCase()

  return (
    <div className="flex items-center gap-3 px-3 py-2.5 rounded-lg hover:bg-slate-50/80 transition-colors group">
      <div className="w-8 h-8 rounded-lg bg-blue-50 flex items-center justify-center shrink-0">
        <FiFile className="w-4 h-4 text-blue-500" />
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-xs font-medium text-slate-700 truncate">{doc?.fileName ?? 'Unknown'}</p>
        <div className="flex items-center gap-1.5 mt-0.5">
          <Badge className={cn("text-[9px] px-1 py-0 gap-0.5", st.cls)}>
            {st.icon}
            {st.label}
          </Badge>
          <span className="text-[9px] text-slate-400">{ext}</span>
        </div>
      </div>
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 w-7 p-0 opacity-0 group-hover:opacity-100 transition-opacity text-slate-400 hover:text-red-500 hover:bg-red-50"
              onClick={(e) => {
                e.stopPropagation()
                if (doc?.fileName) onDelete(doc.fileName)
              }}
              disabled={deleting}
            >
              {deleting ? <FiRefreshCw className="w-3 h-3 animate-spin" /> : <FiTrash2 className="w-3 h-3" />}
            </Button>
          </TooltipTrigger>
          <TooltipContent side="left"><p className="text-xs">Delete document</p></TooltipContent>
        </Tooltip>
      </TooltipProvider>
    </div>
  )
}

function QuickActionChips({ onAction, disabled }: { onAction: (prompt: string) => void; disabled: boolean }) {
  const chips = [
    { label: 'Summarize', prompt: 'Provide a comprehensive summary of all uploaded documents' },
    { label: 'Key Statistics', prompt: 'Extract and list all key statistics, figures, and data points from the documents' },
    { label: 'Executive Brief', prompt: 'Create a concise executive briefing based on the documents' },
    { label: 'Compare Sections', prompt: 'Compare and contrast the main sections across the documents' },
  ]

  return (
    <div className="flex gap-2 overflow-x-auto pb-1">
      {chips.map((chip) => (
        <Button
          key={chip.label}
          variant="outline"
          size="sm"
          className="shrink-0 text-xs h-7 rounded-full border-slate-200 text-slate-500 hover:bg-blue-50 hover:text-blue-600 hover:border-blue-200 transition-all"
          onClick={() => onAction(chip.prompt)}
          disabled={disabled}
        >
          {chip.label}
        </Button>
      ))}
    </div>
  )
}

function AgentStatusBar({ activeAgentId, documentCount }: { activeAgentId: string | null; documentCount: number }) {
  return (
    <div className="px-4 py-2 border-t border-slate-100 bg-white/40 backdrop-blur-sm">
      <div className="max-w-3xl mx-auto flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5">
            <div className={cn("w-1.5 h-1.5 rounded-full", activeAgentId ? "bg-blue-500 animate-pulse" : "bg-emerald-500")} />
            <span className="text-[10px] text-slate-400 font-medium">
              {activeAgentId ? 'Analyzing...' : 'Ready'}
            </span>
          </div>
          <span className="text-[10px] text-slate-300">|</span>
          <span className="text-[10px] text-slate-400">Document Analysis Agent</span>
        </div>
        <span className="text-[10px] text-slate-400">
          {documentCount} doc{documentCount !== 1 ? 's' : ''} loaded
        </span>
      </div>
    </div>
  )
}

// ---- Main Page Component ----

export default function Page() {
  const [sessionId, setSessionId] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [inputValue, setInputValue] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [activeAgentId, setActiveAgentId] = useState<string | null>(null)
  const [documents, setDocuments] = useState<RAGDocument[]>([])
  const [docsLoading, setDocsLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadError, setUploadError] = useState('')
  const [deletingDoc, setDeletingDoc] = useState<string | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [showNewSessionDialog, setShowNewSessionDialog] = useState(false)
  const [sampleMode, setSampleMode] = useState(false)
  const [chatError, setChatError] = useState('')
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    setSessionId(generateUUID())
  }, [])

  useEffect(() => {
    fetchDocs()
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isLoading])

  const fetchDocs = async () => {
    setDocsLoading(true)
    try {
      const res = await getDocuments(RAG_ID)
      if (res.success && Array.isArray(res.documents)) {
        setDocuments(res.documents)
      }
    } catch {
      // silent fail
    }
    setDocsLoading(false)
  }

  const handleUpload = useCallback(async (files: FileList) => {
    setUploading(true)
    setUploadError('')
    setUploadProgress(10)

    const fileArray = Array.from(files)
    for (let i = 0; i < fileArray.length; i++) {
      const file = fileArray[i]
      setUploadProgress(Math.round(((i + 0.5) / fileArray.length) * 80) + 10)
      try {
        const res = await uploadAndTrainDocument(RAG_ID, file)
        if (!res.success) {
          setUploadError(res.error || `Failed to upload ${file.name}`)
        }
      } catch {
        setUploadError(`Failed to upload ${file.name}`)
      }
    }

    setUploadProgress(95)
    await fetchDocs()
    setUploadProgress(100)

    setTimeout(() => {
      setUploading(false)
      setUploadProgress(0)
    }, 600)
  }, [])

  const handleDeleteDoc = useCallback(async (fileName: string) => {
    setDeletingDoc(fileName)
    try {
      const res = await deleteDocuments(RAG_ID, [fileName])
      if (res.success) {
        setDocuments(prev => prev.filter(d => d.fileName !== fileName))
      }
    } catch {
      // silent
    }
    setDeletingDoc(null)
  }, [])

  const handleSendMessage = useCallback(async (text?: string) => {
    const messageText = text || inputValue.trim()
    if (!messageText || isLoading) return

    setChatError('')
    if (!text) setInputValue('')

    const userMsg: ChatMessage = {
      id: generateUUID(),
      role: 'user',
      content: messageText,
      citations: [],
      summaryType: '',
      timestamp: getTimeString(),
    }

    setMessages(prev => [...prev, userMsg])
    setIsLoading(true)
    setActiveAgentId(AGENT_ID)

    try {
      const result = await callAIAgent(messageText, AGENT_ID, { session_id: sessionId })
      const parsed = parseAgentResponse(result)

      const agentMsg: ChatMessage = {
        id: generateUUID(),
        role: 'agent',
        content: parsed.text,
        citations: parsed.citations,
        summaryType: parsed.summaryType,
        timestamp: getTimeString(),
        isError: !result.success,
      }
      setMessages(prev => [...prev, agentMsg])
      if (!result.success) setChatError(parsed.text)
    } catch {
      const errorMsg: ChatMessage = {
        id: generateUUID(),
        role: 'agent',
        content: 'An unexpected error occurred. Please try again.',
        citations: [],
        summaryType: 'error',
        timestamp: getTimeString(),
        isError: true,
      }
      setMessages(prev => [...prev, errorMsg])
      setChatError('Network error. Please check your connection.')
    }

    setIsLoading(false)
    setActiveAgentId(null)
  }, [inputValue, isLoading, sessionId])

  const handleNewSession = useCallback(() => {
    setMessages([])
    setSessionId(generateUUID())
    setChatError('')
    setShowNewSessionDialog(false)
  }, [])

  const handleKeyDown = useCallback((e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSendMessage()
    }
  }, [handleSendMessage])

  const displayMessages = sampleMode ? SAMPLE_MESSAGES : messages
  const displayDocuments = sampleMode ? SAMPLE_DOCUMENTS : documents
  const docCount = displayDocuments.length
  const readyDocCount = displayDocuments.filter(d => (d?.status ?? 'active') === 'active').length

  return (
    <ErrorBoundary>
      <div
        className="min-h-screen font-sans tracking-tight"
        style={{
          background: 'linear-gradient(135deg, hsl(210, 20%, 97%) 0%, hsl(220, 25%, 95%) 35%, hsl(200, 20%, 96%) 70%, hsl(230, 15%, 97%) 100%)',
        }}
      >
        <div className="flex h-screen overflow-hidden">

          {/* ===== SIDEBAR ===== */}
          <div
            className={cn(
              "flex flex-col border-r border-slate-200/60 backdrop-blur-[16px] bg-white/60 transition-all duration-300 shrink-0 overflow-hidden",
              sidebarOpen ? "w-[280px]" : "w-0"
            )}
          >
            {/* Sidebar Header */}
            <div className="px-5 py-4 border-b border-slate-100 shrink-0">
              <div className="flex items-center justify-between">
                <div>
                  <h1 className="text-base font-semibold text-slate-800 tracking-tight">DocuAnalyst</h1>
                  <p className="text-[10px] text-slate-400 mt-0.5">Corporate Document Analysis</p>
                </div>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-7 w-7 p-0 text-slate-400 hover:text-slate-600"
                  onClick={() => setSidebarOpen(false)}
                >
                  <FiX className="w-4 h-4" />
                </Button>
              </div>
            </div>

            {/* Upload */}
            <div className="px-4 pt-4 pb-2 shrink-0">
              <p className="text-[10px] font-medium text-slate-400 uppercase tracking-wider mb-2 px-1">Upload Documents</p>
              <UploadDropzone onUpload={handleUpload} uploading={uploading} uploadProgress={uploadProgress} />
              {uploadError && (
                <div className="mt-2 flex items-start gap-1.5 px-2.5 py-2 rounded-lg bg-red-50 text-red-600">
                  <FiAlertCircle className="w-3 h-3 mt-0.5 shrink-0" />
                  <p className="text-[10px] leading-tight flex-1">{uploadError}</p>
                  <button onClick={() => setUploadError('')} className="shrink-0 hover:text-red-800">
                    <FiX className="w-3 h-3" />
                  </button>
                </div>
              )}
            </div>

            {/* Document List */}
            <div className="flex-1 flex flex-col min-h-0 px-4 pb-2">
              <div className="flex items-center justify-between mb-2 px-1 shrink-0">
                <p className="text-[10px] font-medium text-slate-400 uppercase tracking-wider">
                  Documents ({docCount})
                </p>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-6 w-6 p-0 text-slate-400 hover:text-slate-600"
                  onClick={fetchDocs}
                  disabled={docsLoading}
                >
                  <FiRefreshCw className={cn("w-3 h-3", docsLoading && "animate-spin")} />
                </Button>
              </div>

              <ScrollArea className="flex-1">
                {docsLoading && !sampleMode && displayDocuments.length === 0 ? (
                  <div className="space-y-2 px-1">
                    {[1, 2, 3].map(i => (
                      <div key={i} className="flex items-center gap-3 px-3 py-2.5">
                        <Skeleton className="w-8 h-8 rounded-lg shrink-0" />
                        <div className="flex-1 space-y-1.5">
                          <Skeleton className="h-3 w-3/4" />
                          <Skeleton className="h-2 w-1/2" />
                        </div>
                      </div>
                    ))}
                  </div>
                ) : displayDocuments.length === 0 ? (
                  <div className="text-center py-10 px-4">
                    <FiFile className="w-8 h-8 mx-auto text-slate-200 mb-3" />
                    <p className="text-xs text-slate-400 font-medium">No documents yet</p>
                    <p className="text-[10px] text-slate-300 mt-1">Upload your first document above</p>
                  </div>
                ) : (
                  <div className="space-y-0.5">
                    {displayDocuments.map((doc, idx) => (
                      <DocumentCard
                        key={doc?.fileName ?? idx}
                        doc={doc}
                        onDelete={handleDeleteDoc}
                        deleting={deletingDoc === doc?.fileName}
                      />
                    ))}
                  </div>
                )}
              </ScrollArea>
            </div>

            {/* Bottom Controls */}
            <div className="px-4 py-3 border-t border-slate-100 space-y-2.5 shrink-0">
              <div className="flex items-center justify-between px-1">
                <span className="text-[10px] text-slate-400 font-medium">Sample Data</span>
                <button
                  onClick={() => setSampleMode(prev => !prev)}
                  className={cn("relative w-8 h-[18px] rounded-full transition-colors", sampleMode ? "bg-blue-500" : "bg-slate-200")}
                  aria-label="Toggle sample data"
                >
                  <div className={cn("absolute top-[2px] w-[14px] h-[14px] rounded-full bg-white shadow-sm transition-transform", sampleMode ? "translate-x-[16px]" : "translate-x-[2px]")} />
                </button>
              </div>
              <Button
                variant="outline"
                size="sm"
                className="w-full h-8 text-xs text-slate-500 border-slate-200 hover:text-red-600 hover:border-red-200 hover:bg-red-50 transition-all"
                onClick={() => setShowNewSessionDialog(true)}
              >
                <FiPlus className="w-3 h-3 mr-1.5" />
                New Session
              </Button>
            </div>
          </div>

          {/* ===== MAIN AREA ===== */}
          <div className="flex-1 flex flex-col min-w-0">
            {/* Header */}
            <div className="px-5 py-3 border-b border-slate-200/60 backdrop-blur-[16px] bg-white/50 flex items-center justify-between shrink-0">
              <div className="flex items-center gap-3">
                {!sidebarOpen && (
                  <Button
                    variant="ghost"
                    size="sm"
                    className="h-8 w-8 p-0 text-slate-500"
                    onClick={() => setSidebarOpen(true)}
                  >
                    <FiMenu className="w-4 h-4" />
                  </Button>
                )}
                <div>
                  <h2 className="text-sm font-semibold text-slate-800 tracking-tight">Ask me anything about your documents</h2>
                  <div className="flex items-center gap-2 mt-0.5">
                    <span className="text-[10px] text-slate-400">
                      {readyDocCount} document{readyDocCount !== 1 ? 's' : ''} ready
                    </span>
                    {readyDocCount > 0 && <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />}
                  </div>
                </div>
              </div>
              {sidebarOpen && (
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-8 w-8 p-0 text-slate-400 hover:text-slate-600"
                  onClick={() => setSidebarOpen(false)}
                >
                  <FiMenu className="w-4 h-4" />
                </Button>
              )}
            </div>

            {/* Messages Area */}
            <div className="flex-1 overflow-y-auto min-h-0">
              <div className="max-w-3xl mx-auto px-4 py-6 space-y-5">
                {displayMessages.length === 0 && !isLoading ? (
                  <div className="flex flex-col items-center justify-center py-20 text-center">
                    <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-blue-50 to-indigo-100 flex items-center justify-center mb-5 shadow-sm">
                      <FiSearch className="w-7 h-7 text-blue-400" />
                    </div>
                    <h3 className="text-base font-semibold text-slate-700 mb-1.5">
                      {docCount > 0 ? 'Ready to analyze your documents' : 'Upload your first document to get started'}
                    </h3>
                    <p className="text-xs text-slate-400 max-w-sm leading-relaxed">
                      {docCount > 0
                        ? 'Ask questions, request summaries, or compare sections across your uploaded documents.'
                        : 'Upload PDFs, DOCX, or TXT files using the sidebar. DocuAnalyst will analyze and answer your questions about them.'}
                    </p>
                    {docCount > 0 && (
                      <div className="mt-6">
                        <QuickActionChips onAction={(p) => handleSendMessage(p)} disabled={isLoading || sampleMode} />
                      </div>
                    )}
                  </div>
                ) : (
                  <>
                    {displayMessages.map((msg) =>
                      msg.role === 'user'
                        ? <UserMessage key={msg.id} msg={msg} />
                        : <AgentMessage key={msg.id} msg={msg} />
                    )}
                    {isLoading && <LoadingSkeleton />}
                  </>
                )}
                <div ref={messagesEndRef} />
              </div>
            </div>

            {/* Chat Error */}
            {chatError && !isLoading && (
              <div className="px-4 shrink-0">
                <div className="max-w-3xl mx-auto mb-2">
                  <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-red-50 text-red-600 text-xs">
                    <FiAlertCircle className="w-3.5 h-3.5 shrink-0" />
                    <span className="flex-1 truncate">{chatError}</span>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-6 px-2 text-[10px] text-red-600 hover:bg-red-100 shrink-0"
                      onClick={() => {
                        const lastUserMsg = [...messages].reverse().find(m => m.role === 'user')
                        if (lastUserMsg) {
                          setChatError('')
                          handleSendMessage(lastUserMsg.content)
                        }
                      }}
                    >
                      <FiRefreshCw className="w-3 h-3 mr-1" />
                      Retry
                    </Button>
                    <button onClick={() => setChatError('')} className="shrink-0 hover:text-red-800">
                      <FiX className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* Input Bar */}
            <div className="px-4 pb-3 pt-2 border-t border-slate-100 backdrop-blur-[16px] bg-white/40 shrink-0">
              <div className="max-w-3xl mx-auto space-y-2.5">
                {displayMessages.length > 0 && (
                  <QuickActionChips onAction={(p) => handleSendMessage(p)} disabled={isLoading || sampleMode} />
                )}
                <div className="flex gap-2 items-end">
                  <div className="flex-1 relative">
                    <Textarea
                      ref={textareaRef}
                      placeholder="Summarize the report, ask about specific data..."
                      value={inputValue}
                      onChange={(e) => {
                        if (e.target.value.length <= 2000) {
                          setInputValue(e.target.value)
                        }
                      }}
                      onKeyDown={handleKeyDown}
                      disabled={isLoading || sampleMode}
                      className="min-h-[44px] max-h-[120px] resize-none rounded-xl border-slate-200 bg-white/80 backdrop-blur-sm pr-14 text-sm placeholder:text-slate-400 focus-visible:ring-1 focus-visible:ring-blue-300 focus-visible:border-blue-300"
                      rows={1}
                    />
                    <span className="absolute right-3 bottom-2.5 text-[9px] text-slate-300 pointer-events-none">
                      {inputValue.length}/2000
                    </span>
                  </div>
                  <Button
                    onClick={() => handleSendMessage()}
                    disabled={!inputValue.trim() || isLoading || sampleMode}
                    className="h-[44px] w-[44px] shrink-0 rounded-xl bg-slate-800 hover:bg-slate-700 text-white shadow-md transition-all disabled:opacity-40"
                  >
                    {isLoading
                      ? <FiRefreshCw className="w-4 h-4 animate-spin" />
                      : <FiSend className="w-4 h-4" />
                    }
                  </Button>
                </div>
              </div>
            </div>

            {/* Agent Status */}
            <AgentStatusBar activeAgentId={activeAgentId} documentCount={docCount} />
          </div>
        </div>

        {/* ===== NEW SESSION DIALOG ===== */}
        <Dialog open={showNewSessionDialog} onOpenChange={setShowNewSessionDialog}>
          <DialogContent className="sm:max-w-sm">
            <DialogHeader>
              <DialogTitle className="text-base">Start New Session</DialogTitle>
              <DialogDescription className="text-xs text-slate-500">
                This will clear all chat history and start a fresh conversation. Your uploaded documents will remain.
              </DialogDescription>
            </DialogHeader>
            <DialogFooter className="gap-2 sm:gap-0">
              <Button
                variant="outline"
                size="sm"
                className="text-xs"
                onClick={() => setShowNewSessionDialog(false)}
              >
                Cancel
              </Button>
              <Button
                size="sm"
                className="text-xs bg-red-600 hover:bg-red-700 text-white"
                onClick={handleNewSession}
              >
                Clear & Start New
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </div>
    </ErrorBoundary>
  )
}
