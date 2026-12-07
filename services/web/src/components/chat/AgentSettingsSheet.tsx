'use client';

import { useState, useEffect, useCallback } from 'react';
import { Settings } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Separator } from '@/components/ui/separator';
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetDescription,
  SheetTrigger,
} from '@/components/ui/sheet';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { AGENT_CONFIG } from './agentConfig';
import { cn } from '@/lib/utils';

interface AgentInfo {
  id: string;
  name: string;
  icon: string;
  description: string;
  model: string | null;
  temperature: number;
  is_default: boolean;
}

interface ModelInfo {
  id: string;
  name: string;
  provider: string;
  description: string;
  is_current: boolean;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';

function broadcastSettingsChange() {
  if (typeof BroadcastChannel === 'undefined') return;
  const ch = new BroadcastChannel('agent-settings');
  ch.postMessage('changed');
  ch.close();
}

interface AgentSettingsSheetProps {
  compact?: boolean;
}

export function AgentSettingsSheet({ compact = false }: AgentSettingsSheetProps) {
  const [open, setOpen] = useState(false);
  const [agents, setAgents] = useState<AgentInfo[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [globalDefault, setGlobalDefault] = useState<string>('');
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState<string | null>(null);

  const fetchData = useCallback(async () => {
    setLoading(true);
    try {
      const [agentsRes, modelsRes] = await Promise.all([
        fetch(`${API_URL}/system/agents`),
        fetch(`${API_URL}/system/models`),
      ]);
      if (agentsRes.ok) {
        const data = await agentsRes.json();
        setAgents(data.agents);
      }
      if (modelsRes.ok) {
        const data = await modelsRes.json();
        setModels(data.models);
        setGlobalDefault(data.current);
      }
    } catch (err) {
      console.error('Failed to fetch agent settings:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (open) fetchData();
  }, [open, fetchData]);

  const handleModelChange = async (agentId: string, model: string) => {
    // Optimistic update
    setAgents(prev =>
      prev.map(a =>
        a.id === agentId ? { ...a, model, is_default: false } : a
      )
    );
    setSaving(agentId);
    try {
      const res = await fetch(`${API_URL}/system/agents/${agentId}/config`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      broadcastSettingsChange();
    } catch (err) {
      console.error('Failed to update agent model:', err);
      fetchData(); // Revert on error
    } finally {
      setSaving(null);
    }
  };

  const handleTemperatureChange = async (agentId: string, temperature: number) => {
    // Optimistic update
    setAgents(prev =>
      prev.map(a =>
        a.id === agentId ? { ...a, temperature, is_default: false } : a
      )
    );
    setSaving(agentId);
    try {
      const res = await fetch(`${API_URL}/system/agents/${agentId}/config`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ temperature }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      broadcastSettingsChange();
    } catch (err) {
      console.error('Failed to update agent temperature:', err);
      fetchData();
    } finally {
      setSaving(null);
    }
  };

  const handleReset = async (agentId: string) => {
    setSaving(agentId);
    try {
      await fetch(`${API_URL}/system/agents/${agentId}/config`, {
        method: 'DELETE',
      });
      await fetchData();
      broadcastSettingsChange();
    } catch (err) {
      console.error('Failed to reset agent config:', err);
    } finally {
      setSaving(null);
    }
  };

  const handleResetAll = async () => {
    setSaving('all');
    try {
      await Promise.all(
        agents
          .filter(a => !a.is_default)
          .map(a =>
            fetch(`${API_URL}/system/agents/${a.id}/config`, { method: 'DELETE' })
          )
      );
      await fetchData();
      broadcastSettingsChange();
    } catch (err) {
      console.error('Failed to reset all agents:', err);
    } finally {
      setSaving(null);
    }
  };

  const hasOverrides = agents.some(a => !a.is_default);

  return (
    <Sheet open={open} onOpenChange={setOpen}>
      <SheetTrigger asChild>
        <Button variant="ghost" size={compact ? "sm" : "icon"} className={compact ? "h-7 px-2 text-xs gap-1.5" : "h-8 w-8"}>
          <Settings className="h-3.5 w-3.5" />
          {compact && <span>Settings</span>}
          <span className="sr-only">Agent Settings</span>
        </Button>
      </SheetTrigger>
      <SheetContent
        side="right"
        className="w-full sm:w-[480px] lg:w-[540px] sm:max-w-none overflow-y-auto"
      >
        <SheetHeader>
          <SheetTitle>Agent Configuration</SheetTitle>
          <SheetDescription>
            Model and temperature per agent. Changes apply immediately.
          </SheetDescription>
        </SheetHeader>

        <div className="px-4 pb-6 space-y-6">
          {loading ? (
            <div className="flex items-center justify-center py-12 text-muted-foreground text-sm">
              Loading...
            </div>
          ) : (
            <>
              {agents.map((agent) => {
                const uiConfig = AGENT_CONFIG[agent.id];
                const IconComponent = uiConfig?.icon;
                const effectiveModel = agent.model || globalDefault;

                return (
                  <div key={agent.id} className="space-y-3">
                    <Separator />
                    {/* Agent header */}
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        {IconComponent && (
                          <div className={cn('rounded-md p-2', uiConfig?.bgColor)}>
                            <IconComponent className={cn('h-4 w-4', uiConfig?.color)} />
                          </div>
                        )}
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="font-medium text-sm">{agent.name}</span>
                            {agent.is_default && (
                              <Badge variant="secondary" className="text-[10px] px-1.5 py-0">
                                default
                              </Badge>
                            )}
                          </div>
                          <p className="text-xs text-muted-foreground">{agent.description}</p>
                        </div>
                      </div>
                      {!agent.is_default && (
                        <Button
                          variant="ghost"
                          size="sm"
                          className="text-xs h-7"
                          onClick={() => handleReset(agent.id)}
                          disabled={saving === agent.id}
                        >
                          Reset
                        </Button>
                      )}
                    </div>

                    {/* Model selector */}
                    <div className="space-y-1.5">
                      <label className="text-xs text-muted-foreground">Model</label>
                      <Select
                        value={effectiveModel}
                        onValueChange={(value) => handleModelChange(agent.id, value)}
                        disabled={saving === agent.id}
                      >
                        <SelectTrigger className="h-8 text-xs">
                          <SelectValue placeholder="Select model..." />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectGroup>
                            {models.map((model) => (
                              <SelectItem key={model.id} value={model.id}>
                                <div className="flex items-center gap-1.5">
                                  <span className="font-medium">{model.name}</span>
                                  {model.is_current && (
                                    <span className="text-[10px] text-muted-foreground bg-muted px-1.5 py-0.5 rounded-full leading-none">
                                      global default
                                    </span>
                                  )}
                                </div>
                              </SelectItem>
                            ))}
                          </SelectGroup>
                        </SelectContent>
                      </Select>
                    </div>

                    {/* Temperature slider */}
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <label htmlFor={`temp-${agent.id}`} className="text-xs text-muted-foreground">Temperature</label>
                        <span className="text-xs font-mono text-muted-foreground">
                          {agent.temperature.toFixed(1)}
                        </span>
                      </div>
                      <input
                        id={`temp-${agent.id}`}
                        type="range"
                        min="0"
                        max="2"
                        step="0.1"
                        value={agent.temperature}
                        onChange={(e) => {
                          const temp = parseFloat(e.target.value);
                          // Optimistic local update only
                          setAgents(prev =>
                            prev.map(a =>
                              a.id === agent.id ? { ...a, temperature: temp } : a
                            )
                          );
                        }}
                        onMouseUp={(e) => {
                          const temp = parseFloat((e.target as HTMLInputElement).value);
                          handleTemperatureChange(agent.id, temp);
                        }}
                        onTouchEnd={(e) => {
                          const temp = parseFloat((e.target as HTMLInputElement).value);
                          handleTemperatureChange(agent.id, temp);
                        }}
                        onKeyUp={(e) => {
                          const temp = parseFloat((e.target as HTMLInputElement).value);
                          handleTemperatureChange(agent.id, temp);
                        }}
                        className="w-full h-2 bg-secondary rounded-lg appearance-none cursor-pointer accent-primary"
                        disabled={saving === agent.id}
                      />
                      <div className="flex justify-between text-[10px] text-muted-foreground/50">
                        <span>Precise</span>
                        <span>Creative</span>
                      </div>
                    </div>
                  </div>
                );
              })}

              {/* Reset All button */}
              {hasOverrides && (
                <>
                  <Separator />
                  <div className="flex justify-end">
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={handleResetAll}
                      disabled={saving === 'all'}
                    >
                      Reset All to Defaults
                    </Button>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
