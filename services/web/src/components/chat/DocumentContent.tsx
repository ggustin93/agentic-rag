'use client';

import { useState, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Loader2, AlertCircle, Highlighter } from 'lucide-react';
import type { Source } from '@/types/chat';
import { IframeViewer } from './IframeViewer';
import { PdfViewer } from './PdfViewer';
import { ChunkDocumentViewer } from './ChunkDocumentViewer';
import { highlightTextNodes } from '@/lib/highlight-utils';
import { Button } from '@/components/ui/button';

// Helper to clean API URLs
const getDocumentUrl = (path: string) => {
  const baseUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';
  const cleanPath = path
    .replace(/^documents\//, '')
    .replace(/^data\//, '')
    .normalize('NFC');
  return `${baseUrl}/documents/${cleanPath.split('/').map(encodeURIComponent).join('/')}`;
};

interface DocumentContentProps {
  source: Source;
  showControls?: boolean;
  highlightKeywords?: string[];
}

export function DocumentContent({ source, highlightKeywords = [] }: DocumentContentProps) {
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [mdContent, setMdContent] = useState<string | null>(null);
  const [highlightEnabled, setHighlightEnabled] = useState(true);

  const isPdf = source.path.toLowerCase().endsWith('.pdf');

  // Data Fetch (skip for inline content)
  useEffect(() => {
    // Non-PDF with inline content: render directly without fetch
    if (!isPdf && source.content) {
      setMdContent(source.content);
      setIsLoading(false);
      return;
    }

    // URL-only sources (e.g., scraped web pages): render iframe directly, no fetch needed
    if (source.url && !source.content) {
      setIsLoading(false);
      return;
    }

    const controller = new AbortController();
    setIsLoading(true);
    setError(null);
    setMdContent(null);
    setPdfUrl(null);

    let currentBlobUrl: string | null = null;

    const fetchData = async () => {
      try {
        const res = await fetch(getDocumentUrl(source.path), { signal: controller.signal });

        if (!res.ok) throw new Error(`Status ${res.status}`);

        if (isPdf) {
          const blob = await res.blob();
          if (blob.size === 0) throw new Error("File empty");
          currentBlobUrl = URL.createObjectURL(blob);
          setPdfUrl(currentBlobUrl);
          setIsLoading(false);
        } else {
          const text = await res.text();
          setMdContent(text);
          setIsLoading(false);
        }
      } catch (err) {
        if (err instanceof Error && err.name !== 'AbortError') {
          console.error(err);
          setError(err.message);
          setIsLoading(false);
        }
      }
    };

    fetchData();

    return () => {
      controller.abort();
      // Cleanup blob URL to prevent memory leaks
      if (currentBlobUrl) {
        URL.revokeObjectURL(currentBlobUrl);
      }
    };
  }, [source.path, source.content, source.url, isPdf]);

  // Renderers
  const isWebSource = Boolean(source.url);

  // URL-only sources: iframe without markdown fallback
  if (isWebSource && source.url && !mdContent && !source.content) {
    return (
      <div className="h-full">
        <iframe
          src={source.url}
          className="w-full h-full border-0"
          title={source.title}
          sandbox="allow-same-origin allow-scripts allow-forms allow-popups"
        />
      </div>
    );
  }

  // Web source: show IframeViewer with tabs (BEFORE chunk routing to preserve existing behavior)
  if (isWebSource && source.url && mdContent) {
    // Document URLs (.pdf, .doc, etc.) likely blocked → default to markdown
    // Regular web pages → default to iframe
    const isDocumentUrl = /\.(pdf|doc|docx|xls|xlsx|ppt|pptx)$/i.test(source.url);

    return (
      <IframeViewer
        url={source.url}
        markdownContent={mdContent}
        title={source.title}
        defaultTab={isDocumentUrl ? 'markdown' : 'iframe'}
      />
    );
  }

  // NEW: Chunk + Full Document toggle (when chunk content available)
  if (source.content) {
    return <ChunkDocumentViewer source={source} highlightKeywords={highlightKeywords} />;
  }

  if (error) {
    return (
      <div className="h-full flex flex-col items-center justify-center p-6 text-destructive text-center">
        <AlertCircle className="h-8 w-8 mb-2" />
        <p className="font-semibold">Error loading document</p>
        <p className="text-xs mt-2 font-mono bg-muted p-2 rounded">{error}</p>
      </div>
    );
  }

  if (isLoading && !pdfUrl && !mdContent) {
    return (
      <div className="h-full flex items-center justify-center text-muted-foreground gap-2">
        <Loader2 className="h-5 w-5 animate-spin" /> Loading content...
      </div>
    );
  }

  // Web source: show IframeViewer with tabs
  if (isWebSource && source.url && mdContent) {
    // Document URLs (.pdf, .doc, etc.) likely blocked → default to markdown
    // Regular web pages → default to iframe
    const isDocumentUrl = /\.(pdf|doc|docx|xls|xlsx|ppt|pptx)$/i.test(source.url);

    return (
      <IframeViewer
        url={source.url}
        markdownContent={mdContent}
        title={source.title}
        defaultTab={isDocumentUrl ? 'markdown' : 'iframe'}
      />
    );
  }

  // Regular markdown (non-web sources)
  if (!isPdf && mdContent) {
    return (
      <div className="h-full flex flex-col overflow-hidden bg-background">
        {/* Highlight toggle bar (only when keywords available) */}
        {highlightKeywords.length > 0 && (
          <div className="flex items-center gap-2 border-b bg-muted/30 p-2 shrink-0">
            <Button
              variant={highlightEnabled ? 'secondary' : 'ghost'}
              size="sm"
              onClick={() => setHighlightEnabled(!highlightEnabled)}
              className="ml-auto gap-1.5 h-7"
              title="Highlight search terms"
            >
              <Highlighter className="h-3.5 w-3.5" />
            </Button>
          </div>
        )}
        <div className="flex-1 overflow-auto">
          <div className="max-w-4xl mx-auto px-6 py-8">
            <article className="
              prose prose-sm dark:prose-invert max-w-none
              prose-headings:font-semibold prose-headings:tracking-tight
              prose-h1:text-2xl prose-h1:border-b prose-h1:pb-2 prose-h1:mb-4
              prose-h2:text-xl prose-h2:mt-8 prose-h2:mb-3
              prose-h3:text-lg prose-h3:mt-6 prose-h3:mb-2
              prose-h4:text-base prose-h4:mt-4 prose-h4:mb-2
              prose-p:leading-relaxed
              prose-a:text-primary prose-code:text-foreground prose-pre:bg-muted
              prose-strong:text-foreground prose-strong:font-semibold
              prose-ul:my-4 prose-li:my-1
              prose-table:text-sm prose-th:bg-muted/50
            ">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  // Highlight text nodes using recursive function (ReactMarkdown passes arrays, not strings)
                  p: ({ children }) => (
                    <p>{highlightTextNodes(children, highlightKeywords, highlightEnabled)}</p>
                  ),
                  li: ({ children }) => (
                    <li>{highlightTextNodes(children, highlightKeywords, highlightEnabled)}</li>
                  ),
                  td: ({ children }) => (
                    <td>{highlightTextNodes(children, highlightKeywords, highlightEnabled)}</td>
                  ),
                  th: ({ children }) => (
                    <th>{highlightTextNodes(children, highlightKeywords, highlightEnabled)}</th>
                  ),
                  // Skip code blocks - no highlighting
                }}
              >
                {mdContent}
              </ReactMarkdown>
            </article>
          </div>
        </div>
      </div>
    );
  }

  // PDF rendering using native browser viewer
  if (isPdf && pdfUrl) {
    return (
      <PdfViewer
        file={pdfUrl}
        pageNumber={source.page_number || 1}
        onLoadError={(err) => setError(err.message)}
      />
    );
  }

  return null;
}
