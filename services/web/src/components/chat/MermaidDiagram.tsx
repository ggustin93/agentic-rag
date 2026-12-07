'use client';

import { useEffect, useState, useRef, useCallback } from 'react';
import { Maximize2, X } from 'lucide-react';

// Mermaid singleton for performance — dynamic import defers ~200KB
let mermaidInstance: typeof import('mermaid').default | null = null;

async function getMermaid() {
  if (mermaidInstance) return mermaidInstance;
  const mermaid = (await import('mermaid')).default;
  mermaid.initialize({
    startOnLoad: false,
    theme: 'neutral',
    themeVariables: { fontSize: '16px' },
    flowchart: {
      useMaxWidth: true,
      htmlLabels: true,
      nodeSpacing: 50,
      rankSpacing: 80,
    },
  });
  mermaidInstance = mermaid;
  return mermaid;
}

interface MermaidDiagramProps {
  chart: string;
  ariaLabel?: string;
  /** Use smaller minWidth for narrow containers like sheets */
  compact?: boolean;
}

export function MermaidDiagram({ chart, ariaLabel, compact = false }: MermaidDiagramProps) {
  const ref = useRef<HTMLDivElement>(null);
  const modalRef = useRef<HTMLDivElement>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isExpanded, setIsExpanded] = useState(false);

  const renderDiagram = useCallback(async (targetRef: HTMLDivElement, id: string) => {
    const mermaid = await getMermaid();
    targetRef.innerHTML = '';
    const { svg } = await mermaid.render(id, chart);
    targetRef.innerHTML = svg;

    const svgElement = targetRef.querySelector('svg');
    if (svgElement) {
      svgElement.style.maxWidth = '100%';
      svgElement.style.height = 'auto';
      svgElement.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    }
  }, [chart]);

  useEffect(() => {
    let cancelled = false;

    const loadMermaid = async () => {
      if (ref.current && !cancelled) {
        try {
          await renderDiagram(ref.current, `mermaid-${Date.now()}`);
          if (!cancelled) {
            setIsLoading(false);
            setError(null);
          }
        } catch (err) {
          console.error('Mermaid error:', err);
          if (!cancelled) {
            setError(err instanceof Error ? err.message : 'Diagram render failed');
            setIsLoading(false);
          }
        }
      }
    };
    loadMermaid();

    return () => { cancelled = true; };
  }, [renderDiagram]);

  // Render diagram in modal when expanded
  useEffect(() => {
    if (isExpanded && modalRef.current) {
      renderDiagram(modalRef.current, `mermaid-modal-${Date.now()}`).catch(console.error);
    }
  }, [isExpanded, renderDiagram]);

  // Close modal on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isExpanded) {
        setIsExpanded(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isExpanded]);

  if (error) {
    return (
      <div className="p-4 bg-red-50 rounded border border-red-200 text-sm text-red-600">
        Failed to render diagram: {error}
      </div>
    );
  }

  const minWidth = compact ? '600px' : '800px';

  return (
    <>
      <figure role="img" aria-label={ariaLabel || 'Flowchart diagram'} className="relative">
        <button
          onClick={() => setIsExpanded(true)}
          className="absolute top-2 right-2 z-10 p-1.5 bg-white/90 rounded border border-slate-200 hover:bg-slate-100 transition-colors"
          aria-label="Expand diagram to fullscreen"
          title="Expand diagram"
        >
          <Maximize2 className="w-4 h-4 text-slate-600" />
        </button>

        <div className="relative">
          <div className="overflow-x-auto touch-pan-x scrollbar-thin scrollbar-thumb-slate-300">
            <div className="flex justify-center min-h-[200px] items-center" style={{ minWidth }}>
              {isLoading && (
                <div role="status" aria-live="polite" className="text-sm text-slate-400 animate-pulse">
                  Loading diagram...
                </div>
              )}
              <div ref={ref} className={`w-full ${isLoading ? 'hidden' : ''}`} />
            </div>
          </div>

          {!isLoading && (
            <div className="absolute right-0 top-0 bottom-0 w-8 bg-gradient-to-l from-white to-transparent pointer-events-none" />
          )}
        </div>

        <figcaption className="sr-only">
          {ariaLabel || 'Flowchart showing the data processing pipeline'}
        </figcaption>
      </figure>

      {/* Fullscreen modal — z-[60] to sit above Sheet overlay (z-50) */}
      {isExpanded && (
        <div
          className="fixed inset-0 z-[60] bg-black/50 flex items-center justify-center p-4"
          onClick={() => setIsExpanded(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Expanded diagram view"
        >
          <div
            className="bg-white rounded-xl max-w-6xl w-full max-h-[90vh] overflow-auto p-6"
            onClick={e => e.stopPropagation()}
          >
            <div className="flex justify-between items-center mb-4">
              <h3 className="font-medium text-slate-800">Pipeline Diagram</h3>
              <button
                onClick={() => setIsExpanded(false)}
                className="p-1 hover:bg-slate-100 rounded transition-colors"
                aria-label="Close expanded view"
              >
                <X className="w-5 h-5 text-slate-600" />
              </button>
            </div>
            <div ref={modalRef} className="w-full flex justify-center" />
          </div>
        </div>
      )}
    </>
  );
}
