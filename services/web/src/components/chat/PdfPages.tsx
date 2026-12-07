'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Document, Page, pdfjs } from 'react-pdf';
import 'react-pdf/dist/Page/TextLayer.css';
import 'react-pdf/dist/Page/AnnotationLayer.css';
import { Download, ExternalLink } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { normalizeText, splitByKeywords } from '@/lib/highlight-utils';

// Must be set in the module that renders <Document> (react-pdf README).
pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  'pdfjs-dist/build/pdf.worker.min.mjs',
  import.meta.url
).toString();

export interface PdfViewerProps {
  file: string;
  pageNumber?: number;
  /** Text of the cited chunks: PDF lines found in it are highlighted. */
  passages?: string[];
  /** Search terms, highlighted in the lines that are not part of a cited passage. */
  keywords?: string[];
  onLoadSuccess?: (data: { numPages: number }) => void;
  onLoadError?: (error: Error) => void;
}

const MAX_PAGE_WIDTH = 900;
/** Shorter lines (page numbers, table cells) match a passage too easily by accident. */
const MIN_PASSAGE_LINE = 8;

const squash = (text: string) => normalizeText(text).replace(/\s+/g, ' ').trim();
const escapeHtml = (text: string) =>
  text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/** Pages rendered one under the other at the panel's width, cited text highlighted. */
export function PdfPages({
  file,
  pageNumber = 1,
  passages = [],
  keywords = [],
  onLoadSuccess,
  onLoadError,
}: PdfViewerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [numPages, setNumPages] = useState(0);
  const [hasError, setHasError] = useState(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.min(Math.floor(entry.contentRect.width) - 32, MAX_PAGE_WIDTH))
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const cited = useMemo(() => squash(passages.join(' ')), [passages]);

  const renderText = useCallback(
    ({ str }: { str: string }) => {
      const line = squash(str);
      if (line.length >= MIN_PASSAGE_LINE && cited.includes(line)) {
        return `<mark>${escapeHtml(str)}</mark>`;
      }
      return splitByKeywords(str, keywords)
        .map((part) => (part.isMatch ? `<mark>${escapeHtml(part.text)}</mark>` : escapeHtml(part.text)))
        .join('');
    },
    [cited, keywords]
  );

  if (hasError) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 bg-muted/30 p-8 text-center">
        <p className="font-medium text-foreground">Unable to display PDF</p>
        <div className="flex gap-2">
          <Button asChild variant="outline" size="sm">
            <a href={file} target="_blank" rel="noopener noreferrer">
              <ExternalLink className="mr-2 h-4 w-4" />
              Open in new tab
            </a>
          </Button>
          <Button asChild variant="outline" size="sm">
            <a href={file} download>
              <Download className="mr-2 h-4 w-4" />
              Download
            </a>
          </Button>
        </div>
      </div>
    );
  }

  return (
    <div ref={containerRef} className="pdf-pages h-full min-h-[400px] overflow-auto bg-muted/40 py-4">
      <Document
        file={file}
        loading={<p className="p-6 text-center text-sm text-muted-foreground">Loading PDF...</p>}
        onLoadSuccess={(pdf) => {
          setNumPages(pdf.numPages);
          onLoadSuccess?.({ numPages: pdf.numPages });
        }}
        onLoadError={(error) => {
          setHasError(true);
          onLoadError?.(error);
        }}
      >
        {width > 0 &&
          Array.from({ length: numPages }, (_, index) => (
            <div
              key={index}
              className="mx-auto mb-4 w-fit shadow-md ring-1 ring-border"
              ref={
                index + 1 === pageNumber
                  ? (el) => el?.scrollIntoView({ block: 'start' })
                  : undefined
              }
            >
              <Page
                pageNumber={index + 1}
                width={width}
                customTextRenderer={renderText}
                renderAnnotationLayer={false}
              />
            </div>
          ))}
      </Document>
    </div>
  );
}
