'use client';

import { useState } from 'react';
import { ChevronDown, FileText, Globe, Database, Zap, ExternalLink, Search } from 'lucide-react';
import { MermaidDiagram } from './MermaidDiagram';
import type { SystemConfig, Document, WebSource } from '@/hooks/useSystemInfo';

// --- Sub-components ---

function StatCard({ value, label }: { value: number | string; label: string }) {
  return (
    <div className="bg-white rounded-lg px-4 py-3 border border-slate-200">
      <div className="text-xl font-semibold text-slate-800">{value}</div>
      <div className="text-xs text-slate-500 uppercase">{label}</div>
    </div>
  );
}

function Section({
  title,
  icon: Icon,
  isOpen,
  onToggle,
  badge,
  children,
}: {
  title: string;
  icon: typeof FileText;
  isOpen: boolean;
  onToggle: () => void;
  badge?: number;
  children: React.ReactNode;
}) {
  return (
    <div className="bg-white rounded-lg border border-slate-200">
      <button
        onClick={onToggle}
        className="w-full flex items-center justify-between p-4 text-left hover:bg-slate-50"
      >
        <div className="flex items-center gap-2">
          <Icon className="w-4 h-4 text-slate-600" />
          <h2 className="font-medium text-slate-800">{title}</h2>
          {badge !== undefined && (
            <span className="bg-slate-100 text-slate-600 text-xs px-2 py-0.5 rounded-full">{badge}</span>
          )}
        </div>
        <ChevronDown className={`w-4 h-4 text-slate-400 transition-transform ${isOpen ? 'rotate-180' : ''}`} />
      </button>
      {isOpen && <div className="p-4 pt-4 border-t border-slate-100">{children}</div>}
    </div>
  );
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// --- Mermaid chart definitions ---

const INGESTION_CHART = `graph LR
    subgraph Sources
        PDF[PDF Files]
        WEB[Web Pages]
    end

    PDF --> DOC[Docling]
    WEB --> C4A[Crawl4AI]
    DOC --> MD[Markdown]
    C4A --> MD
    MD --> CHK[Hybrid Chunking]
    CHK --> EMB[Embeddings]
    EMB --> DB[(pgvector)]

    style PDF fill:#ffe4e6,stroke:#f43f5e
    style WEB fill:#e0f2fe,stroke:#0ea5e9
    style DOC fill:#ffe4e6,stroke:#f43f5e
    style C4A fill:#e0f2fe,stroke:#0ea5e9
    style CHK fill:#fef3c7,stroke:#f59e0b
    style EMB fill:#d1fae5,stroke:#10b981
    style DB fill:#d1fae5,stroke:#10b981`;

const RETRIEVAL_CHART = `graph LR
    Q[Query] --> QE[Query Expansion]
    QE --> E[Embed]
    E --> V[Semantic Search]
    E --> F[Lexical Search]
    V --> |Top-K| R[RRF Fusion]
    F --> |Top-K| R
    R --> TR[Title Rerank]
    TR --> CR[Cross-Encoder]
    CR --> L[LLM]

    style Q fill:#f1f5f9,stroke:#64748b
    style QE fill:#fef3c7,stroke:#f59e0b
    style E fill:#d1fae5,stroke:#10b981
    style V fill:#ede9fe,stroke:#8b5cf6
    style F fill:#e0e7ff,stroke:#6366f1
    style R fill:#ccfbf1,stroke:#14b8a6
    style TR fill:#fce7f3,stroke:#ec4899
    style CR fill:#fae8ff,stroke:#d946ef
    style L fill:#fef3c7,stroke:#d97706`;

// --- Main component ---

interface InfoSheetContentProps {
  config: SystemConfig | null;
  documents: Document[];
  webSources: WebSource[];
  loading: boolean;
}

export function InfoSheetContent({ config, documents, webSources, loading }: InfoSheetContentProps) {
  const [openSections, setOpenSections] = useState<string[]>(['sources']);

  const toggle = (id: string) => {
    setOpenSections(prev => prev.includes(id) ? prev.filter(s => s !== id) : [...prev, id]);
  };
  const isOpen = (id: string) => openSections.includes(id);

  const pdfDocs = documents.filter(d => d.type === 'pdf');
  const totalPages = webSources.reduce((acc, s) => acc + s.pages_count, 0);

  return (
    <div className="space-y-4">
      {/* Stats — 2-col grid for sheet width */}
      <div className="grid grid-cols-2 gap-3">
        {loading ? (
          <>
            {[...Array(4)].map((_, i) => (
              <div key={i} className="bg-white rounded-lg px-4 py-3 border border-slate-200 animate-pulse">
                <div className="h-6 bg-slate-200 rounded w-12 mb-1" />
                <div className="h-3 bg-slate-100 rounded w-16" />
              </div>
            ))}
          </>
        ) : (
          <>
            <StatCard value={pdfDocs.length} label="Documents" />
            <StatCard value={webSources.length} label="Websites" />
            <StatCard value={totalPages} label="Web Pages" />
            <StatCard value={config?.llm.model?.split('/').pop() || '-'} label="LLM" />
          </>
        )}
      </div>

      {/* Sections */}
      <div className="space-y-3">
        {/* Data Sources */}
        <Section
          title="Data Sources"
          icon={Database}
          isOpen={isOpen('sources')}
          onToggle={() => toggle('sources')}
          badge={pdfDocs.length + webSources.length}
        >
          {/* Stacked layout for sheet width */}
          <div className="flex flex-col gap-6">
            {/* PDF Documents */}
            <div>
              <h4 className="text-sm font-medium text-slate-700 mb-3 flex items-center gap-1.5">
                <FileText className="w-3.5 h-3.5" />
                PDF Documents
                <span className="text-slate-400 font-normal">({pdfDocs.length})</span>
              </h4>
              {loading ? (
                <div className="text-sm text-slate-400 py-4">Loading...</div>
              ) : pdfDocs.length === 0 ? (
                <div className="text-sm text-slate-400 py-4">No documents ingested</div>
              ) : (
                <div className="space-y-1.5 max-h-80 overflow-y-auto">
                  {pdfDocs.map((doc, i) => (
                    <div key={i} className="flex justify-between text-sm py-2 px-3 bg-slate-50 rounded border border-slate-100 hover:border-slate-200">
                      <span className="text-slate-700 truncate flex-1" title={doc.filename}>
                        {doc.filename}
                      </span>
                      <span className="text-slate-400 text-xs ml-2 shrink-0">{formatSize(doc.size)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Web Sources */}
            <div>
              <h4 className="text-sm font-medium text-slate-700 mb-3 flex items-center gap-1.5">
                <Globe className="w-3.5 h-3.5" />
                Web Sources
                <span className="text-slate-400 font-normal">({webSources.length})</span>
              </h4>
              {loading ? (
                <div className="text-sm text-slate-400 py-4">Loading...</div>
              ) : webSources.length === 0 ? (
                <div className="text-sm text-slate-400 py-4">No websites scraped</div>
              ) : (
                <div className="space-y-1.5 max-h-80 overflow-y-auto">
                  {webSources.map((site, i) => {
                    const domain = (() => {
                      try {
                        return new URL(site.url).hostname.replace('www.', '');
                      } catch {
                        return site.title;
                      }
                    })();

                    return (
                      <div key={i} className="flex justify-between items-center text-sm py-2 px-3 bg-slate-50 rounded border border-slate-100 hover:border-slate-200">
                        <a
                          href={site.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-slate-700 hover:text-blue-600 truncate flex-1 flex items-center gap-1.5"
                          title={site.url}
                        >
                          {domain}
                          <ExternalLink className="w-3 h-3 text-slate-400 shrink-0" />
                        </a>
                        <span className="text-slate-400 text-xs ml-2 shrink-0">{site.pages_count} pages</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        </Section>

        {/* Ingestion Pipeline */}
        <Section title="Ingestion Pipeline" icon={Database} isOpen={isOpen('ingestion')} onToggle={() => toggle('ingestion')}>
          <div className="space-y-6">
            <div className="bg-white rounded-lg border border-slate-200 p-4">
              <MermaidDiagram
                ariaLabel="Ingestion pipeline flowchart"
                chart={INGESTION_CHART}
                compact
              />
            </div>

            {/* Steps — 2-col grid for sheet width */}
            <div className="grid grid-cols-2 gap-3">
              <div className="bg-rose-50 rounded-lg p-4 border border-rose-200">
                <div className="flex items-center gap-2 mb-2">
                  <FileText className="w-4 h-4 text-rose-600" />
                  <h4 className="font-medium text-slate-800 text-sm">Docling</h4>
                </div>
                <p className="text-xs text-slate-600">
                  Parses PDFs preserving structure (tables, headers, lists).
                </p>
              </div>

              <div className="bg-sky-50 rounded-lg p-4 border border-sky-200">
                <div className="flex items-center gap-2 mb-2">
                  <Globe className="w-4 h-4 text-sky-600" />
                  <h4 className="font-medium text-slate-800 text-sm">Crawl4AI</h4>
                </div>
                <p className="text-xs text-slate-600">
                  Scrapes websites with JS rendering, extracts clean markdown.
                </p>
              </div>

              <div className="bg-amber-50 rounded-lg p-4 border border-amber-200">
                <div className="flex items-center gap-2 mb-2">
                  <Zap className="w-4 h-4 text-amber-600" />
                  <h4 className="font-medium text-slate-800 text-sm">Hybrid Chunking</h4>
                </div>
                <p className="text-xs text-slate-600">
                  Token-aware splits respecting document structure. ~{config?.chunking.chunk_size || 512} tokens with heading context.
                </p>
              </div>

              <div className="bg-emerald-50 rounded-lg p-4 border border-emerald-200">
                <div className="flex items-center gap-2 mb-2">
                  <Database className="w-4 h-4 text-emerald-600" />
                  <h4 className="font-medium text-slate-800 text-sm">Embeddings</h4>
                </div>
                <p className="text-xs text-slate-600">
                  OpenAI text-embedding-3-small → {config?.embeddings.dimensions || 1536}D vectors in pgvector.
                </p>
              </div>
            </div>

            <div className="bg-slate-50 rounded-lg p-4 border border-slate-200">
              <p className="text-sm text-slate-600">
                <span className="font-medium text-slate-700">Why Markdown?</span> Universal format that preserves semantics (headings, lists, tables) while staying lightweight. LLMs understand structured context better.
              </p>
            </div>
          </div>
        </Section>

        {/* Retrieval Pipeline */}
        <Section title="Retrieval Pipeline" icon={Search} isOpen={isOpen('pipeline')} onToggle={() => toggle('pipeline')}>
          <div className="space-y-6">
            <div className="bg-white rounded-lg border border-slate-200 p-4">
              <MermaidDiagram
                ariaLabel="Retrieval pipeline: Query → Expansion → Embedding → Semantic + Lexical Search → RRF Fusion → Title Rerank → Cross-Encoder → LLM"
                chart={RETRIEVAL_CHART}
                compact
              />
            </div>

            {/* Steps — 2-col grid for sheet width */}
            <div className="grid grid-cols-2 gap-3">
              <div className="bg-amber-50 rounded-lg p-3 border border-amber-200">
                <div className="flex items-center gap-1.5 mb-1.5">
                  <div className="w-4 h-4 rounded-full bg-amber-600 text-white text-[10px] flex items-center justify-center font-medium">1</div>
                  <h4 className="font-medium text-slate-800 text-xs">Query Expansion</h4>
                </div>
                <p className="text-xs text-slate-600">
                  {config?.retrieval?.query_expansion_enabled ? (
                    <>LLM adds domain synonyms via <span className="font-mono text-[10px]">{config.retrieval.query_expansion_model}</span></>
                  ) : (
                    <span className="text-slate-400">Disabled</span>
                  )}
                </p>
              </div>

              <div className="bg-violet-50 rounded-lg p-3 border border-violet-200">
                <div className="flex items-center gap-1.5 mb-1.5">
                  <div className="w-4 h-4 rounded-full bg-violet-600 text-white text-[10px] flex items-center justify-center font-medium">2</div>
                  <h4 className="font-medium text-slate-800 text-xs">Vector Search</h4>
                </div>
                <p className="text-xs text-slate-600">
                  Cosine similarity on {config?.embeddings.dimensions || 1536}D embeddings (HNSW index).
                </p>
              </div>

              <div className="bg-indigo-50 rounded-lg p-3 border border-indigo-200">
                <div className="flex items-center gap-1.5 mb-1.5">
                  <div className="w-4 h-4 rounded-full bg-indigo-600 text-white text-[10px] flex items-center justify-center font-medium">3</div>
                  <h4 className="font-medium text-slate-800 text-xs">French FTS</h4>
                </div>
                <p className="text-xs text-slate-600">
                  PostgreSQL with French stemming for exact keyword matches.
                </p>
              </div>

              <div className="bg-teal-50 rounded-lg p-3 border border-teal-200">
                <div className="flex items-center gap-1.5 mb-1.5">
                  <div className="w-4 h-4 rounded-full bg-teal-600 text-white text-[10px] flex items-center justify-center font-medium">4</div>
                  <h4 className="font-medium text-slate-800 text-xs">RRF Fusion</h4>
                </div>
                <p className="text-xs text-slate-600">
                  Merges vector + FTS rankings with k={config?.retrieval?.rrf_k || 60}.
                </p>
              </div>

              <div className="bg-pink-50 rounded-lg p-3 border border-pink-200">
                <div className="flex items-center gap-1.5 mb-1.5">
                  <div className="w-4 h-4 rounded-full bg-pink-600 text-white text-[10px] flex items-center justify-center font-medium">5</div>
                  <h4 className="font-medium text-slate-800 text-xs">Title Rerank</h4>
                </div>
                <p className="text-xs text-slate-600">
                  {config?.retrieval?.title_rerank_enabled ? (
                    <>Boosts matching titles +{((config.retrieval.title_rerank_boost || 0.15) * 100).toFixed(0)}%</>
                  ) : (
                    <span className="text-slate-400">Disabled</span>
                  )}
                </p>
              </div>

              <div className="bg-fuchsia-50 rounded-lg p-3 border border-fuchsia-200">
                <div className="flex items-center gap-1.5 mb-1.5">
                  <div className="w-4 h-4 rounded-full bg-fuchsia-600 text-white text-[10px] flex items-center justify-center font-medium">6</div>
                  <h4 className="font-medium text-slate-800 text-xs">Cross-Encoder</h4>
                </div>
                <p className="text-xs text-slate-600">
                  {config?.retrieval?.reranker_enabled ? (
                    <>Neural rerank → top {config.retrieval.reranker_top_k} results (+20-35% precision)</>
                  ) : (
                    <span className="text-slate-400">Disabled</span>
                  )}
                </p>
              </div>
            </div>

            <div className="bg-slate-50 rounded-lg p-4 border border-slate-200">
              <p className="text-sm text-slate-600">
                <span className="font-medium text-slate-700">Why this pipeline?</span>{' '}
                Query expansion addresses vocabulary mismatch. RRF fusion combines semantic and lexical signals without manual weight tuning.
                Title reranking boosts precision when document titles match query keywords.
                Cross-encoder reranking reads query + document together for deep semantic understanding, improving precision by 20-35%.
              </p>
            </div>

            <div className="bg-slate-50 rounded-lg p-4 border border-slate-200">
              <div>
                <span className="text-sm text-slate-600">Reciprocal Rank Fusion:</span>
                <code className="ml-2 text-sm font-mono text-slate-800">RRF(d) = Σ 1/(k + rank)</code>
                <span className="ml-2 text-xs text-slate-500">k={config?.retrieval?.rrf_k || 60}</span>
              </div>
            </div>
          </div>
        </Section>

        {/* Configuration */}
        <Section title="Configuration" icon={Zap} isOpen={isOpen('config')} onToggle={() => toggle('config')}>
          {config ? (
            <div className="grid grid-cols-2 gap-4">
              <div className="bg-slate-50 rounded p-3 border border-slate-200">
                <div className="text-xs text-slate-500 uppercase mb-1">LLM</div>
                <div className="font-medium text-slate-800">{config.llm.model}</div>
                <div className="text-xs text-slate-500">Provider: {config.llm.provider}</div>
              </div>
              <div className="bg-slate-50 rounded p-3 border border-slate-200">
                <div className="text-xs text-slate-500 uppercase mb-1">Embeddings</div>
                <div className="font-medium text-slate-800">{config.embeddings.model}</div>
                <div className="text-xs text-slate-500">{config.embeddings.dimensions} dimensions</div>
              </div>
              <div className="bg-slate-50 rounded p-3 border border-slate-200">
                <div className="text-xs text-slate-500 uppercase mb-1">Chunking</div>
                <div className="font-medium text-slate-800">{config.chunking.chunk_size} tokens</div>
                <div className="text-xs text-slate-500">Overlap: {config.chunking.chunk_overlap}</div>
              </div>
              <div className="bg-slate-50 rounded p-3 border border-slate-200">
                <div className="text-xs text-slate-500 uppercase mb-1">Vector DB</div>
                <div className="font-medium text-slate-800">Supabase pgvector</div>
                <div className="text-xs text-slate-500">HNSW index</div>
              </div>
            </div>
          ) : (
            <div className="text-sm text-slate-400 py-4">Loading configuration...</div>
          )}
        </Section>
      </div>
    </div>
  );
}
