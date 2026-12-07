/**
 * Utility functions for keyword highlighting with accent-insensitive matching.
 * Used to highlight search terms in document viewers.
 */

import { ReactNode, Children, isValidElement, cloneElement, createElement, Fragment } from 'react';

/**
 * Normalize text for accent-insensitive matching.
 * Removes diacritics and lowercases for comparison.
 */
export function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

/**
 * Build a highlight pattern from keywords.
 * Escapes special regex characters and joins with alternation.
 */
export function buildHighlightPattern(keywords: string[]): RegExp {
  if (!keywords.length) return /(?!)/gi; // Never matches

  const escaped = keywords.map((k) =>
    normalizeText(k).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  );
  return new RegExp(`(${escaped.join('|')})`, 'gi');
}

/**
 * Split text into highlighted/non-highlighted parts.
 * Returns array of segments with isMatch flag indicating if segment should be highlighted.
 *
 * @param text - The original text to split
 * @param keywords - Keywords to match (accent-insensitive)
 * @returns Array of text segments with match indicators
 */
export function splitByKeywords(
  text: string,
  keywords: string[]
): { text: string; isMatch: boolean }[] {
  if (!keywords.length || !text) return [{ text, isMatch: false }];

  const pattern = buildHighlightPattern(keywords);
  const normalizedText = normalizeText(text);
  const parts: { text: string; isMatch: boolean }[] = [];

  let lastIndex = 0;
  let match: RegExpExecArray | null;

  // Reset regex state
  pattern.lastIndex = 0;

  while ((match = pattern.exec(normalizedText)) !== null) {
    // Prevent infinite loop on zero-length matches
    if (match[0].length === 0) {
      pattern.lastIndex++;
      continue;
    }
    // Add non-matching text before this match
    if (match.index > lastIndex) {
      parts.push({ text: text.slice(lastIndex, match.index), isMatch: false });
    }
    // Add matching text (use original text to preserve case/accents)
    parts.push({
      text: text.slice(match.index, match.index + match[0].length),
      isMatch: true,
    });
    lastIndex = match.index + match[0].length;
  }

  // Add remaining non-matching text
  if (lastIndex < text.length) {
    parts.push({ text: text.slice(lastIndex), isMatch: false });
  }

  return parts.length ? parts : [{ text, isMatch: false }];
}

/**
 * Count the number of keyword matches in text.
 */
export function countMatches(text: string, keywords: string[]): number {
  if (!keywords.length || !text) return 0;

  const pattern = buildHighlightPattern(keywords);
  const normalizedText = normalizeText(text);
  const matches = normalizedText.match(pattern);
  return matches?.length || 0;
}

/**
 * Recursively process React children to highlight text nodes.
 * ReactMarkdown passes arrays of React nodes, not plain strings,
 * so we need to traverse the tree and highlight text nodes within.
 *
 * @param children - React children (can be string, element, or array)
 * @param keywords - Keywords to highlight
 * @param enabled - Whether highlighting is enabled
 * @returns Processed children with highlighted text nodes
 */
export function highlightTextNodes(
  children: ReactNode,
  keywords: string[],
  enabled: boolean
): ReactNode {
  if (!enabled || !keywords.length) return children;

  return Children.map(children, (child) => {
    // Text node → apply highlighting
    if (typeof child === 'string') {
      const parts = splitByKeywords(child, keywords);
      // No matches found - return original text
      if (parts.length === 1 && !parts[0].isMatch) return child;
      // Create highlighted spans with proper keys to avoid React warnings
      return createElement(
        Fragment,
        null,
        parts.map((part, i) =>
          part.isMatch
            ? createElement(
                'mark',
                {
                  key: i,
                  className: 'bg-[var(--highlight)] text-[var(--highlight-foreground)] px-0.5 rounded-sm',
                },
                part.text
              )
            : createElement(Fragment, { key: i }, part.text)
        )
      );
    }

    // Number node → convert to string and return (no highlighting needed)
    if (typeof child === 'number') {
      return child;
    }

    // React element → recurse into children
    if (isValidElement(child) && child.props.children) {
      return cloneElement(child, {
        ...child.props,
        children: highlightTextNodes(child.props.children, keywords, enabled),
      });
    }

    // null, undefined, boolean, or element without children → return as-is
    return child;
  });
}
