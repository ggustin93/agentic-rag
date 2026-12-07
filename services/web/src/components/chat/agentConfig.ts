import { FileSearch, CloudSun, LucideIcon } from 'lucide-react';

/**
 * Centralized agent configuration for UI consistency across all components.
 * Used by: AgentSelector, ChatInput (@ mentions), Welcome cards
 */
export interface AgentConfig {
  id: string;
  name: string;
  icon: LucideIcon;
  color: string;
  bgColor: string;
  description: string;
  keywords: string[];
}

export const AGENT_CONFIG: Record<string, AgentConfig> = {
  rag: {
    id: 'rag',
    name: 'Documents',
    icon: FileSearch,
    color: 'text-blue-600',
    bgColor: 'bg-blue-500/10',
    description: 'Document knowledge base',
    keywords: ['rag', 'documents', 'doc', 'kb', 'knowledge', 'search'],
  },
  weather: {
    id: 'weather',
    name: 'Weather',
    icon: CloudSun,
    color: 'text-sky-600',
    bgColor: 'bg-sky-500/10',
    description: 'Current conditions',
    keywords: ['weather', 'forecast', 'temperature'],
  },
};

// Ordered list for UI display (welcome cards, dropdowns)
export const AGENT_LIST: AgentConfig[] = [
  AGENT_CONFIG.rag,
  AGENT_CONFIG.weather,
];

// Agent ID mapping (includes aliases for @ mentions)
export const AGENT_ALIASES: Record<string, string> = {
  // RAG / Documents
  rag: 'rag',
  assistant: 'rag',
  default: 'rag',
  kb: 'rag',
  documents: 'rag',
  doc: 'rag',
  // Weather
  weather: 'weather',
  forecast: 'weather',
};

// Get config by ID (handles aliases)
export function getAgentConfig(id: string): AgentConfig | undefined {
  const normalizedId = AGENT_ALIASES[id.toLowerCase()] || id.toLowerCase();
  return AGENT_CONFIG[normalizedId];
}
