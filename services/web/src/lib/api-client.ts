import type { ChatRequest, StreamEvent } from '@/types/chat';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';

// Stream timeout in milliseconds (90s > backend's typical 60s timeout)
const STREAM_TIMEOUT_MS = 90000;

// Known SSE event types for validation
const VALID_EVENT_TYPES = new Set(['token', 'sources', 'tool_call', 'done', 'error', 'agent_used', 'confidence_warning']);

/**
 * Stream chat responses using Server-Sent Events
 * @param request Chat request with message
 * @param onEvent Callback for each SSE event
 */
export async function streamChat(
  request: ChatRequest,
  onEvent: (event: StreamEvent) => void
): Promise<void> {
  // AbortController for proper timeout cancellation
  const abortController = new AbortController();
  const timeoutId = setTimeout(() => {
    abortController.abort();
  }, STREAM_TIMEOUT_MS);

  let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;

  try {
    const response = await fetch(`${API_URL}/chat/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
      signal: abortController.signal,
    });

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    reader = response.body?.getReader() ?? null;
    const decoder = new TextDecoder();

    if (!reader) {
      throw new Error('No response body');
    }

    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();

      if (done) break;

      // Accumulate chunks in buffer to handle split events
      buffer += decoder.decode(value, { stream: true });

      // Parse SSE format: events are separated by "\n\n"
      const events = buffer.split('\n\n');
      buffer = events.pop() || ''; // Keep incomplete event in buffer

      for (const eventText of events) {
        if (!eventText.trim()) continue;

        let eventType: string | null = null;
        let data: string | null = null;

        for (const line of eventText.split('\n')) {
          if (line.startsWith('event:')) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            data = line.slice(5).trim();
          }
        }

        if (eventType && data) {
          // Validate event type before processing
          if (!VALID_EVENT_TYPES.has(eventType)) {
            console.warn(`Unknown SSE event type: ${eventType}`);
            continue;
          }

          try {
            const parsed = JSON.parse(data);
            const event: StreamEvent = {
              type: eventType as StreamEvent['type'],
              content: parsed.content || '',
              sources: parsed.sources,
              cited_indices: parsed.cited_indices,
              highlight_keywords: parsed.highlight_keywords,
            };

            // Add tool_call specific fields
            if (eventType === 'tool_call') {
              event.tool_name = parsed.tool_name;
              event.tool_args = parsed.tool_args;
              event.execution_time_ms = parsed.execution_time_ms;
              event.tool_result = parsed.tool_result;
            }

            // Add agent_used specific fields
            if (eventType === 'agent_used') {
              event.agent_id = parsed.agent_id;
            }

            // Add confidence_warning specific fields
            if (eventType === 'confidence_warning') {
              event.max_similarity = parsed.max_similarity;
            }

            onEvent(event);
          } catch (e) {
            console.error('Failed to parse SSE data:', e);
          }
        }
      }
    }
  } catch (error) {
    // Handle abort (timeout) errors with a clearer message
    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error('Stream timeout: server did not respond within 90 seconds');
    }
    throw error;
  } finally {
    clearTimeout(timeoutId);
    reader?.releaseLock();
  }
}
