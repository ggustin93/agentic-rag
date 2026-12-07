'use client';

import { useState } from 'react';
import {
  Cloud,
  CloudDrizzle,
  CloudFog,
  CloudLightning,
  CloudMoon,
  CloudRain,
  CloudSnow,
  CloudSun,
  Code2,
  Droplets,
  MapPin,
  Moon,
  Sun,
  Wind,
  type LucideIcon,
} from 'lucide-react';

/**
 * Custom UI for the weather agent: renders the `get_weather` tool result as a card.
 *
 * Example of per-agent UI. The tool returns JSON (see packages/core/tools/weather_tool.py),
 * the `tool_call` SSE event carries it as `tool_result`, and ToolCallBadge picks this
 * component for `get_weather` through its `toolRenderers` map.
 */

export interface WeatherHour {
  time: string; // local "HH:MM"
  temperature: number;
  code: number;
  isDay: boolean;
}

export interface WeatherData {
  location: string;
  condition: string;
  unit: string;
  updatedAt: string; // local "HH:MM"
  temperature: number;
  humidity: number;
  windKmh: number;
  code: number;
  isDay: boolean;
  hours: WeatherHour[]; // empty when no forecast was requested
  raw: unknown;
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/** Parse the tool result. Returns null when it is not a weather payload (UI falls back). */
export function parseWeatherResult(result?: string): WeatherData | null {
  if (!result) return null;
  try {
    const parsed = JSON.parse(result);
    const raw = parsed?.raw_api_response;
    const current = raw?.current;
    if (
      typeof parsed.location !== 'string' ||
      !current ||
      !isNum(current.temperature_2m) ||
      !isNum(current.weather_code)
    ) {
      return null;
    }
    const hourly = raw.hourly;
    const hours: WeatherHour[] = Array.isArray(hourly?.time)
      ? hourly.time
          .map((t: string, i: number) => ({
            time: String(t).slice(11, 16),
            temperature: hourly.temperature_2m?.[i],
            code: hourly.weather_code?.[i],
            isDay: hourly.is_day ? hourly.is_day[i] === 1 : true,
          }))
          .filter((h: WeatherHour) => isNum(h.temperature) && isNum(h.code))
      : [];
    return {
      location: parsed.location,
      condition: typeof parsed.condition === 'string' ? parsed.condition : '',
      unit: typeof parsed.unit === 'string' ? parsed.unit : '°C',
      updatedAt: String(current.time ?? '').slice(11, 16),
      temperature: current.temperature_2m,
      humidity: current.relative_humidity_2m,
      windKmh: current.wind_speed_10m,
      code: current.weather_code,
      isDay: current.is_day !== 0,
      hours,
      raw,
    };
  } catch {
    return null;
  }
}

/** WMO weather code → icon and short label. */
function sky(code: number, isDay: boolean): { Icon: LucideIcon; label: string } {
  if (code === 0) return { Icon: isDay ? Sun : Moon, label: 'Clear' };
  if (code <= 2) return { Icon: isDay ? CloudSun : CloudMoon, label: 'Partly cloudy' };
  if (code === 3) return { Icon: Cloud, label: 'Overcast' };
  if (code === 45 || code === 48) return { Icon: CloudFog, label: 'Fog' };
  if (code >= 51 && code <= 57) return { Icon: CloudDrizzle, label: 'Drizzle' };
  if ((code >= 61 && code <= 67) || (code >= 80 && code <= 82)) return { Icon: CloudRain, label: 'Rain' };
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return { Icon: CloudSnow, label: 'Snow' };
  if (code >= 95) return { Icon: CloudLightning, label: 'Thunderstorm' };
  return { Icon: Cloud, label: 'Cloudy' };
}

const round = (n: number) => Math.round(n);

export function WeatherCard({ data }: { data: WeatherData }) {
  const [showRaw, setShowRaw] = useState(false);
  const { Icon, label } = sky(data.code, data.isDay);
  const temps = data.hours.map((h) => h.temperature);
  const strip = data.hours.filter((_, i) => i % 3 === 0).slice(0, 8);
  const condition = data.condition || label;

  return (
    <section
      aria-label={`Weather in ${data.location}`}
      className="overflow-hidden rounded-xl border border-sky-200/70 bg-white text-gray-900 animate-in fade-in slide-in-from-bottom-1 duration-300 motion-reduce:animate-none"
    >
      <div className="flex items-start justify-between gap-3 px-4 pt-4">
        <div className="min-w-0 flex-1">
          <p className="flex items-center gap-1.5 text-sm font-semibold">
            <MapPin className="size-4 shrink-0 text-sky-600" aria-hidden />
            <span className="truncate">{data.location}</span>
          </p>
          <div className="mt-2 flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <span className="text-5xl font-semibold leading-none tracking-tight tabular-nums">
              {round(data.temperature)}
              <span className="ml-0.5 text-2xl font-normal text-gray-500">{data.unit}</span>
            </span>
            <span className="text-sm capitalize text-gray-700">{condition}</span>
          </div>
        </div>
        <Icon className="size-10 shrink-0 text-sky-600 sm:size-14" strokeWidth={1.25} role="img" aria-label={label} />
      </div>

      <dl className="mt-4 flex flex-wrap gap-x-6 gap-y-2 px-4 pb-4 text-sm">
        <div className="flex items-center gap-1.5 whitespace-nowrap">
          <Droplets className="size-4 text-sky-600" aria-hidden />
          <dt className="text-gray-600">Humidity</dt>
          <dd className="font-medium tabular-nums">{isNum(data.humidity) ? `${data.humidity}%` : '–'}</dd>
        </div>
        <div className="flex items-center gap-1.5 whitespace-nowrap">
          <Wind className="size-4 text-sky-600" aria-hidden />
          <dt className="text-gray-600">Wind</dt>
          <dd className="font-medium tabular-nums">{isNum(data.windKmh) ? `${data.windKmh} km/h` : '–'}</dd>
        </div>
        {temps.length > 0 && (
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <dt className="text-gray-600">Next 24 h</dt>
            <dd className="font-medium tabular-nums">
              {round(Math.min(...temps))}° to {round(Math.max(...temps))}°
            </dd>
          </div>
        )}
      </dl>

      {strip.length > 0 && (
        <ol
          aria-label="Forecast, every 3 hours"
          className="flex overflow-x-auto border-t border-sky-100 bg-sky-50/60 [scrollbar-width:thin]"
        >
          {strip.map((h, i) => {
            const s = sky(h.code, h.isDay);
            return (
              <li key={h.time} className="flex min-w-12 flex-1 flex-col items-center gap-1.5 py-3 text-xs">
                <span className="tabular-nums text-gray-600">{i === 0 ? 'Now' : h.time}</span>
                <s.Icon className="size-5 text-sky-700" strokeWidth={1.5} role="img" aria-label={s.label} />
                <span className="font-medium tabular-nums">{round(h.temperature)}°</span>
              </li>
            );
          })}
        </ol>
      )}

      <footer className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t border-sky-100 px-4 py-2 text-xs text-gray-600">
        <span>
          Open-Meteo{data.updatedAt && <> · updated {data.updatedAt} local time</>}
        </span>
        <button
          type="button"
          onClick={() => setShowRaw((v) => !v)}
          aria-expanded={showRaw}
          className="inline-flex items-center gap-1 rounded px-1.5 py-1 font-medium text-sky-700 hover:bg-sky-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-600"
        >
          <Code2 className="size-3.5" aria-hidden />
          {showRaw ? 'Hide raw response' : 'Raw response'}
        </button>
      </footer>

      {showRaw && (
        <pre className="max-h-64 overflow-auto border-t border-gray-800 bg-gray-900 p-3 font-mono text-xs text-green-400 whitespace-pre-wrap break-words">
          {JSON.stringify(data.raw, null, 2)}
        </pre>
      )}
    </section>
  );
}
