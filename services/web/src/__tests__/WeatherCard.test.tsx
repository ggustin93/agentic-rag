import { render, screen, fireEvent } from '@testing-library/react';
import { ToolCallBadge } from '@/components/chat/ToolCallBadge';
import { parseWeatherResult } from '@/components/chat/WeatherCard';

const hours = Array.from({ length: 24 }, (_, i) => `2026-12-07T${String((15 + i) % 24).padStart(2, '0')}:00`);
const payload = JSON.stringify({
  formatted: 'Paris: 1.4°C, foggy, humidity 94%, wind 3.6 km/h',
  location: 'Paris',
  condition: 'foggy',
  unit: '°C',
  raw_api_response: {
    current: { time: '2026-12-07T15:00', temperature_2m: 1.4, relative_humidity_2m: 94, weather_code: 45, wind_speed_10m: 3.6, is_day: 1 },
    hourly: {
      time: hours,
      temperature_2m: hours.map((_, i) => (i === 5 ? -0.7 : i === 10 ? 2.1 : 1)),
      weather_code: hours.map(() => 3),
      is_day: hours.map((_, i) => (i < 2 ? 1 : 0)),
    },
  },
});

describe('WeatherCard', () => {
  it('renders the weather tool result as a card instead of the generic badge', () => {
    render(<ToolCallBadge toolCalls={[{ tool_name: 'get_weather', tool_args: { location: 'Paris' }, tool_result: payload }]} />);

    expect(screen.getByRole('region', { name: 'Weather in Paris' })).toBeInTheDocument();
    expect(screen.getByText('foggy')).toBeInTheDocument();
    expect(screen.getByText('94%')).toBeInTheDocument();
    expect(screen.getByText('-1° to 2°')).toBeInTheDocument();
    expect(screen.getAllByRole('listitem')).toHaveLength(8); // every 3 h over 24 h
    expect(screen.queryByText('Retrieved real-time weather data')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Raw response' }));
    expect(screen.getByText(/"weather_code": 45/)).toBeInTheDocument();
  });

  it('falls back to the generic badge when the result is not a weather payload', () => {
    render(<ToolCallBadge toolCalls={[{ tool_name: 'get_weather', tool_args: {}, tool_result: 'Unable to fetch weather for Paris' }]} />);

    expect(screen.getByText('Retrieved real-time weather data')).toBeInTheDocument();
    expect(parseWeatherResult('not json')).toBeNull();
  });
});
