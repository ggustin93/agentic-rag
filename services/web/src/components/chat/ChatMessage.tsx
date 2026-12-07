'use client';

import React from 'react';
import { Avatar, AvatarFallback } from '@/components/ui/avatar';
import { Card } from '@/components/ui/card';
import { cn } from '@/lib/utils';
import type { ChatMessage as ChatMessageType, Source } from '@/types/chat';
import { GroupedSourcesList } from './GroupedSourcesList';
import { ToolCallBadge } from './ToolCallBadge';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

// Strip citation references like [1], [2], [10] from LLM output
function stripCitations(content: string): string {
  return content.replace(/\s*\[\d+\]/g, '');
}

// Fix broken markdown list syntax where LLM puts line breaks after numbers
// Converts: "1.\n\n**Content**" → "1. **Content**"
function fixBrokenLists(content: string): string {
  // Fix numbered lists: "1.\n\n" or "1.\n" followed by content
  return content.replace(/^(\d+\.)\s*\n+/gm, '$1 ');
}

interface ChatMessageProps {
  message: ChatMessageType;
  onOpenDocument?: (source: Source, highlightKeywords?: string[]) => void;
}

export function ChatMessage({ message, onOpenDocument }: ChatMessageProps) {
  const isUser = message.role === 'user';
  return (
    <div
      className={cn(
        'flex gap-3 mb-4',
        isUser ? 'justify-end' : 'justify-start'
      )}
    >
      {!isUser && (
        <Avatar className="h-8 w-8 flex-shrink-0">
          <AvatarFallback className="bg-primary text-primary-foreground">
            AI
          </AvatarFallback>
        </Avatar>
      )}

      <Card
        className={cn(
          'px-4 py-3 max-w-[80%]',
          isUser
            ? 'bg-primary text-primary-foreground'
            : 'bg-muted'
        )}
      >
        {isUser ? (
          <p className="text-sm whitespace-pre-wrap break-words">
            {message.content}
          </p>
        ) : (
          <div className="prose prose-sm dark:prose-invert max-w-none text-foreground">
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                p: ({ node, children, ...rest }) => (
                  <p className="text-sm mb-2 last:mb-0" {...rest}>{children}</p>
                ),
                ul: ({ node, children, ...rest }) => (
                  <ul className="text-sm list-disc list-outside mb-2 pl-5 space-y-0.5" {...rest}>{children}</ul>
                ),
                ol: ({ node, children, ...rest }) => (
                  <ol className="text-sm list-decimal list-outside mb-2 pl-5 space-y-0.5" {...rest}>{children}</ol>
                ),
                li: ({ node, children, ...rest }) => {
                  // Skip empty list items (LLM sometimes generates "- " with no content)
                  const hasContent = React.Children.toArray(children).some(
                    (child) => (typeof child === 'string' ? child.trim() : child)
                  );
                  if (!hasContent) return null;
                  return <li className="text-sm leading-snug" {...rest}>{children}</li>;
                },
                strong: ({ node, children, ...rest }) => (
                  <strong className="font-semibold" {...rest}>{children}</strong>
                ),
                em: ({ node, children, ...rest }) => (
                  <em className="italic" {...rest}>{children}</em>
                ),
                code: ({ node, children, className, ...rest }) => {
                  const isInline = !className;
                  return isInline ? (
                    <code className="bg-background/50 px-1 py-0.5 rounded text-xs font-mono text-foreground" {...rest}>
                      {children}
                    </code>
                  ) : (
                    <code className="block text-xs font-mono text-foreground whitespace-pre-wrap break-words" {...rest}>
                      {children}
                    </code>
                  );
                },
                pre: ({ node, children, ...rest }) => (
                  <pre className="bg-background/50 p-3 rounded-md mb-2 text-foreground whitespace-pre-wrap break-words font-sans text-sm" {...rest}>
                    {children}
                  </pre>
                ),
                blockquote: ({ node, children, ...rest }) => (
                  <blockquote className="border-l-2 border-primary/50 pl-3 italic text-sm mb-2 text-foreground" {...rest}>
                    {children}
                  </blockquote>
                ),
                h1: ({ node, children, ...rest }) => (
                  <span className="text-lg font-bold" {...rest}>{children}</span>
                ),
                h2: ({ node, children, ...rest }) => (
                  <span className="text-base font-bold" {...rest}>{children}</span>
                ),
                h3: ({ node, children, ...rest }) => (
                  <span className="text-sm font-bold" {...rest}>{children}</span>
                ),
                a: ({ node, href, children, ...rest }) => (
                  <a
                    href={href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline hover:no-underline"
                    {...rest}
                  >
                    {children}
                  </a>
                ),
                table: ({ node, children, ...rest }) => (
                  <div className="overflow-x-auto mb-2">
                    <table className="text-xs border-collapse w-full" {...rest}>
                      {children}
                    </table>
                  </div>
                ),
                th: ({ node, children, ...rest }) => (
                  <th className="border border-border px-2 py-1 bg-background/50 font-semibold text-left" {...rest}>
                    {children}
                  </th>
                ),
                td: ({ node, children, ...rest }) => (
                  <td className="border border-border px-2 py-1" {...rest}>
                    {children}
                  </td>
                ),
              }}
            >
              {fixBrokenLists(stripCitations(message.content))}
            </ReactMarkdown>
          </div>
        )}

        {/* Tool calls */}
        {!isUser && message.toolCalls && message.toolCalls.length > 0 && (
          <ToolCallBadge toolCalls={message.toolCalls} />
        )}

        {/* Grouped sources with multi-chunk display */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <GroupedSourcesList
            sources={message.sources}
            citedIndices={message.citedIndices}
            onOpenDocument={onOpenDocument}
            highlightKeywords={message.highlightKeywords}
          />
        )}
      </Card>

      {isUser && (
        <Avatar className="h-8 w-8 flex-shrink-0">
          <AvatarFallback className="bg-secondary text-secondary-foreground">
            U
          </AvatarFallback>
        </Avatar>
      )}
    </div>
  );
}
