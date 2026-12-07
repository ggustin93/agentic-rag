'use client';

import dynamic from 'next/dynamic';
import { Loader2 } from 'lucide-react';

export type { PdfViewerProps } from './PdfPages';

/** PDF viewer, loaded in the browser only (pdf.js needs the DOM and a worker). */
export const PdfViewer = dynamic(() => import('./PdfPages').then((m) => m.PdfPages), {
  ssr: false,
  loading: () => (
    <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
      <Loader2 className="mr-2 h-5 w-5 animate-spin" />
      Loading PDF...
    </div>
  ),
});
