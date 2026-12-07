export interface Source {
  title: string;
  path: string;
  similarity: number;
  rerank_score?: number;     // Cross-encoder relevance score (more accurate than similarity)
  url?: string;              // Original URL for scraped web content
  content?: string;          // Inline content (non-PDF sources render without fetch)
  metadata?: {               // Full metadata for future use
    url?: string;
    source?: string;
    category?: string;
    language?: string;
    crawled_at?: string;
    [key: string]: unknown;  // Allow additional metadata fields with unknown type
  };
  // PDF page number support
  page_number?: number;      // First page (for auto-scroll)
  page_range?: string;       // Formatted range (e.g., "p. 5-7" or "p. 5")
  // Multi-chunk support: all chunks from same document
  allChunks?: Source[];      // When opening from grouped view, contains all chunks
}

// Grouped sources for multi-chunk display per document
export interface GroupedSource {
  documentPath: string;      // Unique identifier (path)
  title: string;             // Document title
  url?: string;              // Original URL if web source
  maxSimilarity: number;     // Highest chunk similarity (vector distance)
  maxRerankScore?: number;   // Highest rerank score (cross-encoder, more accurate)
  chunks: Source[];          // All chunks from this document, sorted by relevance
}

export interface ToolCallMetadata {
  tool_name: string;
  tool_args: Record<string, unknown>;
  execution_time_ms?: number;
  tool_result?: string;  // Raw JSON result from tool (for debug display)
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  sources?: Source[];
  citedIndices?: number[];  // 1-based indices of sources cited in response
  toolCalls?: ToolCallMetadata[];  // Tools called during this message
  highlightKeywords?: string[];  // Keywords from search query for highlighting in document viewers
  // Anti-hallucination: confidence warning when sources have low similarity
  confidenceWarning?: string;  // Warning message from backend
  maxSimilarity?: number;      // Maximum similarity score of sources
  // Agent routing: which agent actually handled this message (informational only)
  agentUsed?: string;
}

export interface ChatRequest {
  message: string;
  session_id?: string;
  model?: string;
  agent_id?: string;  // Agent to use (e.g., 'rag', 'weather')
}

export interface StreamEvent {
  type: 'token' | 'done' | 'error' | 'sources' | 'tool_call' | 'confidence_warning' | 'agent_used';
  content: string;
  sources?: Source[];
  cited_indices?: number[];  // 1-based indices from backend (snake_case from API)
  highlight_keywords?: string[];  // Keywords from search query for highlighting
  tool_name?: string;
  tool_args?: Record<string, unknown>;
  execution_time_ms?: number;
  tool_result?: string;  // Raw JSON result for debug display
  // Anti-hallucination: confidence warning fields
  max_similarity?: number;  // Maximum similarity when warning is emitted
  // Agent routing: which agent actually handled the request
  agent_id?: string;
}
