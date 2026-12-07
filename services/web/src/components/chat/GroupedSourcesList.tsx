'use client';

import { useState } from 'react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip';
import {
  ChevronRight,
  FileText,
  Globe2,
  FileType,
  Layers,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import type { Source, GroupedSource } from '@/types/chat';

// --- Utility Functions ---

/**
 * Get the best relevance score for a source.
 * Prefers rerank_score (cross-encoder) over similarity (vector distance).
 */
function getRelevanceScore(source: Source): number {
  return source.rerank_score ?? source.similarity;
}

/**
 * Group sources by document path, preserving all chunks per document.
 * Returns groups sorted by highest chunk relevance (descending).
 * Uses rerank_score when available (more accurate than similarity).
 */
export function groupSourcesByDocument(sources: Source[]): GroupedSource[] {
  if (!sources?.length) return [];

  const grouped = new Map<string, GroupedSource>();

  for (const source of sources) {
    const key = source.path;
    const relevance = getRelevanceScore(source);

    if (!grouped.has(key)) {
      grouped.set(key, {
        documentPath: key,
        title: source.title,
        url: source.url,
        maxSimilarity: source.similarity,
        maxRerankScore: source.rerank_score,
        chunks: [],
      });
    }

    const group = grouped.get(key)!;
    group.chunks.push(source);
    group.maxSimilarity = Math.max(group.maxSimilarity, source.similarity);
    if (source.rerank_score !== undefined) {
      group.maxRerankScore = Math.max(group.maxRerankScore ?? 0, source.rerank_score);
    }
  }

  // Sort chunks within each group by relevance (rerank_score preferred, desc)
  // then deduplicate by trimmed content (hybrid search can return same chunk via FTS + vector)
  for (const group of grouped.values()) {
    group.chunks.sort((a, b) => getRelevanceScore(b) - getRelevanceScore(a));

    const seen = new Set<string>();
    group.chunks = group.chunks.filter((chunk) => {
      const key = (chunk.content || '').trim();
      if (!key) return true;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }

  // Sort groups by max relevance (rerank_score preferred, desc)
  const result = Array.from(grouped.values()).sort((a, b) => {
    const aScore = a.maxRerankScore ?? a.maxSimilarity;
    const bScore = b.maxRerankScore ?? b.maxSimilarity;
    return bScore - aScore;
  });

  return result;
}

/**
 * Filter sources (remove PDF-only externals + low relevance) and group by document.
 * Limits to MAX_DOCUMENTS groups, but preserves ALL chunks per document.
 * Sources below MIN_RELEVANCE_SCORE are filtered out to avoid showing irrelevant documents.
 */
export function filterAndGroupSources(
  sources: Source[],
  citedIndices: number[],
  maxDocuments: number = 5,
  minRelevanceScore: number = 0.05
): GroupedSource[] {
  if (!sources?.length) return [];

  const citedSet = new Set(citedIndices);

  // Filter out PDF-only external references AND low-relevance sources
  // Mark cited sources first: [n] refers to the position in the unfiltered list
  const sourcesWithCitation = sources.map((source, index) => ({
    ...source,
    _isCited: citedSet.has(index + 1),
  }));

  const validSources = sourcesWithCitation.filter((source) => {
    const isPdfOnlyExternal =
      source.url?.toLowerCase().endsWith('.pdf') &&
      !source.content &&
      !source.metadata?.content;
    if (isPdfOnlyExternal) return false;

    // Filter out very low relevance sources (< 5%)
    const relevance = getRelevanceScore(source);
    return relevance >= minRelevanceScore;
  });

  // Group all sources
  const allGroups = groupSourcesByDocument(validSources);

  // Identify cited groups
  const isCitedGroup = (g: GroupedSource) =>
    g.chunks.some((c) => (c as Source & { _isCited?: boolean })._isCited);

  const citedCount = allGroups.filter(isCitedGroup).length;
  const maxUncited = Math.max(0, maxDocuments - citedCount);

  // Select groups: all cited + top uncited (up to limit), maintaining sort order
  // This preserves the descending similarity order from groupSourcesByDocument
  let uncitedIncluded = 0;
  return allGroups.filter((group) => {
    if (isCitedGroup(group)) return true;
    if (uncitedIncluded < maxUncited) {
      uncitedIncluded++;
      return true;
    }
    return false;
  });
}

/**
 * Compute adaptive display scores for document groups.
 *
 * When all raw scores cluster tightly (stdDev < 0.05), rescales
 * [min..max] → [0.50..0.99] so users see meaningful differentiation.
 * When variance is naturally high, returns raw scores unchanged.
 */
function computeDisplayScores(groups: GroupedSource[]): Map<string, number> {
  const scores = groups.map((g) => g.maxRerankScore ?? g.maxSimilarity);
  const n = scores.length;
  const result = new Map<string, number>();

  if (n <= 1) {
    groups.forEach((g, i) => result.set(g.documentPath, scores[i]));
    return result;
  }

  const mean = scores.reduce((a, b) => a + b, 0) / n;
  const variance = scores.reduce((a, s) => a + (s - mean) ** 2, 0) / n;
  const stdDev = Math.sqrt(variance);

  if (stdDev >= 0.05) {
    // Natural variance is high enough — raw scores are meaningful
    groups.forEach((g, i) => result.set(g.documentPath, scores[i]));
    return result;
  }

  // Low variance: rescale [min..max] → [0.50..0.99]
  const min = Math.min(...scores);
  const max = Math.max(...scores);
  const range = max - min;

  groups.forEach((g, i) => {
    const normalized =
      range > 0 ? 0.50 + ((scores[i] - min) / range) * 0.49 : 0.75;
    result.set(g.documentPath, normalized);
  });

  return result;
}

// --- Components ---

function SourceTypeIcon({ source }: { source: Source }) {
  if (source.url) return <Globe2 className="h-3 w-3 text-blue-500" />;
  if (source.path.toLowerCase().endsWith('.pdf'))
    return <FileType className="h-3 w-3 text-red-500" />;
  return <FileText className="h-3 w-3 text-green-500" />;
}

interface SimpleSourceCardProps {
  group: GroupedSource;
  displayScore?: number;
  onOpenDocument?: (source: Source, highlightKeywords?: string[]) => void;
  highlightKeywords?: string[];
}

/**
 * Format relevance score for display with appropriate UX treatment.
 * Returns display text and badge variant based on score ranges.
 */
function formatRelevanceScore(score: number): {
  text: string;
  variant: 'default' | 'secondary' | 'outline' | 'destructive';
  tooltip: string;
} {
  const percentage = Math.round(score * 100);

  if (percentage >= 50) {
    return {
      text: `${percentage}%`,
      variant: 'default',
      tooltip: 'High relevance - This document closely matches your question',
    };
  }
  if (percentage >= 25) {
    return {
      text: `${percentage}%`,
      variant: 'secondary',
      tooltip: 'Moderate relevance - This document contains partially relevant information',
    };
  }
  return {
    text: 'Low',
    variant: 'outline',
    tooltip: 'Low relevance - This document may contain limited information',
  };
}

/**
 * Simplified source card - just shows icon, title, chunk count, and relevance score.
 * When clicked, opens DocumentViewer with all chunks attached.
 * Displays rerank_score (cross-encoder relevance) when available, falling back to similarity.
 */
function SimpleSourceCard({ group, displayScore: overrideScore, onOpenDocument, highlightKeywords = [] }: SimpleSourceCardProps) {
  const hasMultipleChunks = group.chunks.length > 1;
  const bestChunk = group.chunks[0];

  const rawScore = group.maxRerankScore ?? group.maxSimilarity;
  const scoreDisplay = formatRelevanceScore(overrideScore ?? rawScore);

  const handleClick = () => {
    if (!onOpenDocument) return;

    const sourceWithChunks: Source = {
      ...bestChunk,
      allChunks: group.chunks,
    };
    onOpenDocument(sourceWithChunks, highlightKeywords);
  };

  return (
    <Button
      variant="ghost"
      size="sm"
      className="h-auto py-1.5 px-2 text-[11px] hover:bg-muted w-full justify-start"
      onClick={handleClick}
    >
      <div className="flex items-center gap-1.5 w-full min-w-0">
        <SourceTypeIcon source={bestChunk} />
        <span className="truncate font-medium">{group.title}</span>
        {hasMultipleChunks && (
          <Badge
            variant="outline"
            className="text-[9px] px-1 py-0 shrink-0 gap-0.5"
          >
            <Layers className="h-2.5 w-2.5" />
            {group.chunks.length}
          </Badge>
        )}
        <Tooltip delayDuration={300}>
          <TooltipTrigger asChild>
            <Badge
              variant={scoreDisplay.variant}
              className="text-[9px] px-1 py-0 shrink-0 ml-auto cursor-help"
            >
              {scoreDisplay.text}
            </Badge>
          </TooltipTrigger>
          <TooltipContent side="left" className="max-w-[200px]">
            <p className="font-medium">Score de pertinence</p>
            <p className="text-[10px] mt-0.5 opacity-80">{scoreDisplay.tooltip}</p>
          </TooltipContent>
        </Tooltip>
      </div>
    </Button>
  );
}

// --- Main Export ---

interface GroupedSourcesListProps {
  sources: Source[];
  citedIndices?: number[];
  onOpenDocument?: (source: Source, highlightKeywords?: string[]) => void;
  maxDocuments?: number;
  highlightKeywords?: string[];
}

export function GroupedSourcesList({
  sources,
  citedIndices = [],
  onOpenDocument,
  maxDocuments = 5,
  highlightKeywords = [],
}: GroupedSourcesListProps) {
  const [isExpanded, setIsExpanded] = useState(true);

  const groupedSources = filterAndGroupSources(
    sources,
    citedIndices,
    maxDocuments
  );

  if (!groupedSources.length) return null;

  // Compute adaptive display scores (rescales when all scores cluster tightly)
  const displayScores = computeDisplayScores(groupedSources);

  // Count total chunks across all groups
  const totalChunks = groupedSources.reduce(
    (sum, g) => sum + g.chunks.length,
    0
  );

  return (
    <div className="mt-3 pt-3 border-t border-border/50">
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="flex items-center gap-1 text-xs text-muted-foreground mb-2 hover:text-foreground transition-colors"
      >
        <ChevronRight
          className={cn(
            'h-3 w-3 transition-transform duration-200',
            isExpanded && 'rotate-90'
          )}
        />
        <span>
          Sources ({groupedSources.length} docs, {totalChunks} excerpts)
        </span>
      </button>

      {/* Animated content container using CSS Grid for smooth height transitions */}
      <div
        className={cn(
          'grid transition-all duration-200 ease-out',
          isExpanded ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'
        )}
      >
        <div className="overflow-hidden">
          <div className="flex flex-col gap-1">
            {groupedSources.map((group) => (
              <SimpleSourceCard
                key={group.documentPath}
                group={group}
                displayScore={displayScores.get(group.documentPath)}
                onOpenDocument={onOpenDocument}
                highlightKeywords={highlightKeywords}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
