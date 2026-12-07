'use client';

import { useState, useMemo, type ReactNode } from 'react';
import type { ToolCallMetadata } from '@/types/chat';
import {
  BookOpen,
  ChevronDown,
  ChevronRight,
  CloudSun,
  Code2,
  FileText,
  Search,
  Terminal,
  Wrench,
  Zap,
  type LucideIcon,
} from 'lucide-react';
import { WeatherCard, parseWeatherResult } from './WeatherCard';

/**
 * Custom UI per tool: map a tool name to a component that renders its result.
 * Return null to fall back to the generic badge (e.g. when the tool failed).
 */
const toolRenderers: Record<string, (call: ToolCallMetadata) => ReactNode | null> = {
  get_weather: (call) => {
    const data = parseWeatherResult(call.tool_result);
    return data ? <WeatherCard data={data} /> : null;
  },
};

// Tool metadata with enhanced visual identity
const toolMetadata: Record<string, {
  icon: LucideIcon;
  displayName: string;
  description: string;
  color: string;
  bgColor: string;
  borderColor: string;
  iconBg: string;
}> = {
  get_weather: {
    icon: CloudSun,
    displayName: 'Weather API',
    description: 'Retrieved real-time weather data',
    color: 'text-sky-700',
    bgColor: 'bg-sky-50',
    borderColor: 'border-sky-200',
    iconBg: 'bg-sky-100',
  },
  search_knowledge_base: {
    icon: Search,
    displayName: 'Knowledge Search',
    description: 'Searched internal knowledge base',
    color: 'text-indigo-700',
    bgColor: 'bg-indigo-50',
    borderColor: 'border-indigo-200',
    iconBg: 'bg-indigo-100',
  },
  // Skill tools (pydantic-ai-skills, legacy)
  load_skill: {
    icon: BookOpen,
    displayName: 'Load Skill',
    description: 'Loading a specialized skill',
    color: 'text-emerald-700',
    bgColor: 'bg-emerald-50',
    borderColor: 'border-emerald-200',
    iconBg: 'bg-emerald-100',
  },
  read_skill_resource: {
    icon: FileText,
    displayName: 'Read Resource',
    description: 'Reading skill resources',
    color: 'text-emerald-700',
    bgColor: 'bg-emerald-50',
    borderColor: 'border-emerald-200',
    iconBg: 'bg-emerald-100',
  },
  run_skill_script: {
    icon: Terminal,
    displayName: 'Run Script',
    description: 'Running a skill script',
    color: 'text-emerald-700',
    bgColor: 'bg-emerald-50',
    borderColor: 'border-emerald-200',
    iconBg: 'bg-emerald-100',
  },
};

// Fallback for unknown tools
const defaultToolMetadata = {
  icon: Wrench,
  displayName: 'Tool',
  description: 'External tool execution',
  color: 'text-gray-700',
  bgColor: 'bg-gray-50',
  borderColor: 'border-gray-200',
  iconBg: 'bg-gray-100',
};

// Grouped tool call with count
interface GroupedToolCall {
  tool_name: string;
  count: number;
  // Keep first call's data for display (args, etc.)
  firstCall: ToolCallMetadata;
  // All calls for expanded view
  allCalls: ToolCallMetadata[];
}

interface ToolCallBadgeProps {
  toolCalls?: ToolCallMetadata[];
}

export function ToolCallBadge({ toolCalls }: ToolCallBadgeProps) {
  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);
  // Track which tool responses are shown (by "groupIndex-callIndex")
  const [showResponse, setShowResponse] = useState<Set<string>>(new Set());

  // Group consecutive identical tool calls (preserves execution order)
  const groupedTools = useMemo((): GroupedToolCall[] => {
    if (!toolCalls || toolCalls.length === 0) return [];

    const groups: GroupedToolCall[] = [];

    toolCalls.forEach((call) => {
      const lastGroup = groups[groups.length - 1];

      // Group consecutive calls with same tool_name
      if (lastGroup && lastGroup.tool_name === call.tool_name) {
        lastGroup.count++;
        lastGroup.allCalls.push(call);
      } else {
        // New tool or different from previous → create new group
        groups.push({
          tool_name: call.tool_name,
          count: 1,
          firstCall: call,
          allCalls: [call],
        });
      }
    });

    return groups;
  }, [toolCalls]);

  if (groupedTools.length === 0) {
    return null;
  }

  const totalCalls = toolCalls?.length || 0;

  return (
    <div className="mt-4 space-y-2">
      {/* Header badge - show total if different from groups */}
      {totalCalls > 1 && (
        <div className="flex items-center gap-2 text-xs text-gray-500 mb-2">
          <Zap className="w-3.5 h-3.5" />
          <span className="font-medium">{totalCalls} tool calls</span>
        </div>
      )}

      {groupedTools.map((group, index) => {
        const render = toolRenderers[group.tool_name];
        const custom = render ? group.allCalls.map(render) : [];
        if (custom.length > 0 && custom.every(Boolean)) {
          return <div key={index}>{custom.map((node, i) => <div key={i}>{node}</div>)}</div>;
        }

        const metadata = toolMetadata[group.tool_name] || defaultToolMetadata;

        // Debug: Log unknown tools to help identify mapping issues
        if (!toolMetadata[group.tool_name]) {
          console.warn(`[ToolCallBadge] Unknown tool: "${group.tool_name}", using fallback. Known tools:`, Object.keys(toolMetadata));
        }
        const isExpanded = expandedIndex === index;

        // A search shows what was searched: one line per query, in call order
        const queries = group.allCalls
          .map((call) => call.tool_args?.query)
          .filter((q): q is string => typeof q === 'string' && q.length > 0);

        // Check if expandable (has args or has result)
        const hasArgs = group.allCalls.some(
          (call) => (call.tool_args && Object.keys(call.tool_args).length > 0) || call.tool_result
        );

        return (
          <div
            key={index}
            className={`
              rounded-lg border transition-all duration-200
              ${metadata.borderColor} ${metadata.bgColor}
              hover:shadow-sm
            `}
          >
            {/* Tool Header */}
            <div className="flex items-center">
              {/* Clickable area for expand/collapse */}
              <button
                onClick={() => hasArgs && setExpandedIndex(isExpanded ? null : index)}
                aria-expanded={hasArgs ? isExpanded : undefined}
                className={`
                  flex-1 px-3 py-2.5 flex items-center gap-3 text-left
                  ${hasArgs ? 'cursor-pointer' : 'cursor-default'}
                `}
                disabled={!hasArgs}
              >
                {/* Icon */}
                <div className={`
                  shrink-0 w-8 h-8 rounded-lg flex items-center justify-center
                  ${metadata.iconBg}
                `}>
                  <metadata.icon className={`w-4 h-4 ${metadata.color}`} aria-hidden="true" />
                </div>

                {/* Tool Info */}
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <span className={`font-semibold text-sm ${metadata.color}`}>
                      {metadata.displayName}
                    </span>
                    {/* Count badge for multiple calls */}
                    {group.count > 1 && (
                      <span className={`
                        inline-flex items-center justify-center
                        px-1.5 py-0.5 rounded-full text-xs font-medium
                        ${metadata.iconBg} ${metadata.color}
                      `}>
                        ×{group.count}
                      </span>
                    )}
                  </div>
                  {queries.length > 0 ? (
                    <span className="block mt-1 space-y-0.5">
                      {queries.map((query, i) => (
                        <span key={i} className="flex gap-1.5 text-xs text-gray-600">
                          {queries.length > 1 && (
                            <span className="shrink-0 tabular-nums text-gray-500">{i + 1}.</span>
                          )}
                          <span className="break-words">{query}</span>
                        </span>
                      ))}
                    </span>
                  ) : (
                    <p className="text-xs text-gray-600 mt-0.5">{metadata.description}</p>
                  )}
                </div>
              </button>

              {/* Right side actions */}
              <div className="flex items-center gap-2 pr-3">
                {/* JSON Response Toggle - subtle icon */}
                {group.allCalls.some(call => call.tool_result && call.tool_result.trim().length > 0) && (
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      const responseKey = `${index}-json`;
                      const newSet = new Set(showResponse);
                      if (showResponse.has(responseKey)) {
                        newSet.delete(responseKey);
                      } else {
                        newSet.add(responseKey);
                      }
                      setShowResponse(newSet);
                    }}
                    aria-expanded={showResponse.has(`${index}-json`)}
                    className={`
                      p-1.5 rounded transition-all duration-200
                      ${showResponse.has(`${index}-json`)
                        ? 'bg-violet-100 text-violet-600'
                        : 'text-gray-400 hover:text-violet-600 hover:bg-violet-50'
                      }
                    `}
                    title="View JSON response"
                  >
                    <Code2 className="w-4 h-4" />
                  </button>
                )}

                {/* Expand/Collapse Icon */}
                {hasArgs && (
                  <button
                    onClick={() => setExpandedIndex(isExpanded ? null : index)}
                    aria-expanded={isExpanded}
                    className="p-1 rounded hover:bg-black/5 transition-colors"
                  >
                    {isExpanded ? (
                      <ChevronDown className="w-4 h-4 text-gray-400" />
                    ) : (
                      <ChevronRight className="w-4 h-4 text-gray-400" />
                    )}
                  </button>
                )}
              </div>
            </div>

            {/* JSON Response Panel (from header icon) */}
            {showResponse.has(`${index}-json`) && (
              <div className="px-3 pb-3 pt-0">
                <div className="border-t border-gray-200/50 pt-2">
                  <div className="bg-gray-900 rounded-md p-3 border border-gray-700 overflow-x-auto max-h-64 overflow-y-auto">
                    <pre className="text-xs font-mono text-green-400 whitespace-pre-wrap break-words">
                      {group.allCalls.map((call, callIndex) => {
                        if (!call.tool_result) return null;
                        try {
                          const parsed = JSON.parse(call.tool_result);
                          // Extract raw_api_response if available (if the tool returns one)
                          const displayData = parsed.raw_api_response ?? parsed;
                          return (
                            <span key={callIndex}>
                              {group.count > 1 && <span className="text-gray-500">{`/* Call ${callIndex + 1} */\n`}</span>}
                              {JSON.stringify(displayData, null, 2)}
                              {callIndex < group.allCalls.length - 1 && '\n\n'}
                            </span>
                          );
                        } catch {
                          return (
                            <span key={callIndex}>
                              {group.count > 1 && <span className="text-gray-500">{`/* Call ${callIndex + 1} */\n`}</span>}
                              {call.tool_result}
                              {callIndex < group.allCalls.length - 1 && '\n\n'}
                            </span>
                          );
                        }
                      })}
                    </pre>
                  </div>
                </div>
              </div>
            )}

            {/* Expanded Arguments Section */}
            {isExpanded && hasArgs && (
              <div className="px-3 pb-3 pt-0">
                <div className="border-t border-gray-200/50 pt-2">
                  {group.allCalls.map((call, callIndex) => {
                    const hasToolArgs = call.tool_args && Object.keys(call.tool_args).length > 0;

                    if (!hasToolArgs) {
                      return null;
                    }

                    return (
                      <div key={callIndex} className="mb-3 last:mb-0">
                        {/* Show call number if multiple calls */}
                        {group.count > 1 && (
                          <div className="text-xs font-medium text-gray-500 mb-1">
                            Call {callIndex + 1}
                          </div>
                        )}

                        {/* Arguments */}
                        {hasToolArgs && (
                          <div className="bg-white/60 rounded-md p-3 border border-gray-200/50">
                            <dl className="space-y-2">
                              {Object.entries(call.tool_args).map(([key, value]) => (
                                <div key={key} className="flex flex-col">
                                  <dt className="text-xs font-mono font-semibold text-gray-700 mb-0.5">
                                    {key}:
                                  </dt>
                                  <dd className="text-xs font-mono text-gray-600 pl-3 break-words">
                                    {typeof value === 'object'
                                      ? JSON.stringify(value, null, 2)
                                      : String(value)}
                                  </dd>
                                </div>
                              ))}
                            </dl>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
