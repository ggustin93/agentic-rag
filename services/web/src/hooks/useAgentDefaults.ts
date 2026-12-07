'use client';

import { useEffect, useState, useCallback } from 'react';

interface AgentDefault {
  id: string;
  model: string | null;
  temperature: number;
}

interface AgentDefaultsState {
  agents: AgentDefault[];
  loading: boolean;
}

/**
 * Fetches agent defaults from /system/agents on mount.
 * Returns helpers to look up effective model/temperature per agent.
 * Call refresh() after settings changes to pick up new values.
 */
export function useAgentDefaults() {
  const [state, setState] = useState<AgentDefaultsState>({
    agents: [],
    loading: false,
  });

  const fetchAgents = useCallback(async () => {
    const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';
    setState(prev => ({ ...prev, loading: true }));

    try {
      const res = await fetch(`${apiUrl}/system/agents`);
      if (res.ok) {
        const data = await res.json();
        setState({
          agents: data.agents.map((a: Record<string, unknown>) => ({
            id: a.id as string,
            model: a.model as string | null,
            temperature: a.temperature as number,
          })),
          loading: false,
        });
      } else {
        setState(prev => ({ ...prev, loading: false }));
      }
    } catch {
      setState(prev => ({ ...prev, loading: false }));
    }
  }, []);

  useEffect(() => {
    fetchAgents();
  }, [fetchAgents]);

  // Listen for settings changes from AgentSettingsSheet via BroadcastChannel
  useEffect(() => {
    if (typeof BroadcastChannel === 'undefined') return;
    const channel = new BroadcastChannel('agent-settings');
    channel.onmessage = () => fetchAgents();
    return () => channel.close();
  }, [fetchAgents]);

  const getAgentModel = useCallback(
    (agentId: string): string | null => {
      const agent = state.agents.find(a => a.id === agentId);
      return agent?.model ?? null;
    },
    [state.agents]
  );

  const getAgentTemperature = useCallback(
    (agentId: string): number | null => {
      const agent = state.agents.find(a => a.id === agentId);
      return agent?.temperature ?? null;
    },
    [state.agents]
  );

  return {
    agents: state.agents,
    loading: state.loading,
    getAgentModel,
    getAgentTemperature,
    refresh: fetchAgents,
  };
}
