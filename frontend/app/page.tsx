'use client';

import dynamic from 'next/dynamic';
import { useMemo, useRef, useState } from 'react';
import { analyze } from '@/lib/api';
import type { AnalyzeResponse, BirthInput } from '@/lib/types';
import { BirthForm } from './components/BirthForm';
import { ChatPanel } from './components/ChatPanel';
import { EvalPanel } from './components/EvalPanel';
import { ReadingPanel } from './components/ReadingPanel';

const HoroscopeWheel = dynamic(
  () => import('./components/HoroscopeWheel').then((mod) => mod.HoroscopeWheel),
  {
    ssr: false,
    loading: () => (
      <div className="panel">
        <h2>Horoscope chart</h2>
        <p>Loading chart…</p>
      </div>
    ),
  }
);

const defaultInput: BirthInput = {
  name: 'Guest',
  birth_date: '1990-01-01',
  birth_time: '12:00',
  birth_place: 'Chennai, India',
  timezone: '+05:30',
};

function makeSessionId() {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

export default function HomePage() {
  const sessionId = useRef(makeSessionId()).current;

  const [form, setForm] = useState<BirthInput>(defaultInput);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit() {
    try {
      setLoading(true);
      setError(null);
      const response = await analyze(form);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong');
    } finally {
      setLoading(false);
    }
  }

  const profileBadges = useMemo(() => {
    if (!result) return [] as string[];
    return [
      `Ascendant: ${result.chart.profile.ascendant_sign}`,
      `Moon: ${result.chart.profile.moon_sign}`,
      `Sun: ${result.chart.profile.sun_sign}`,
    ];
  }, [result]);

  return (
    <main className="page">
      <div className="four-grid">

        {/* TOP-LEFT: birth form */}
        <div className="panel">
          <div className="eyebrow">Final RAG Agent</div>
          <h1>Vedic Astrology AI Agent</h1>
          <p>
            Enter birth details to generate a chart, then ask the RAG agent any question —
            powered by LangGraph, LangChain, and OpenAI.
          </p>
          <BirthForm value={form} onChange={setForm} onSubmit={handleSubmit} loading={loading} />

          {error ? (
            <div
              className="reading-card"
              style={{ marginTop: 16, borderColor: '#fecaca', background: '#fff1f2' }}
            >
              <strong>Backend error</strong>
              <p style={{ marginBottom: 0 }}>{error}</p>
            </div>
          ) : null}

          {profileBadges.length > 0 ? (
            <div className="badge-row">
              {profileBadges.map((badge) => (
                <span className="badge" key={badge}>{badge}</span>
              ))}
            </div>
          ) : null}

          <div className="footer-note">
            Chart engine: PyEphem + Lahiri ayanamsha. RAG: LangChain + ChromaDB + gpt-4o-mini.
          </div>
        </div>

        {/* TOP-RIGHT: live RAG chat */}
        <ChatPanel chart={result?.chart ?? null} sessionId={sessionId} />

        {/* BOTTOM-LEFT: South Indian Rasi chart */}
        <HoroscopeWheel chart={result?.chart ?? null} />

        {/* BOTTOM-RIGHT: structured horoscope reading */}
        <ReadingPanel reading={result?.reading ?? null} />

      </div>

      {/* EVALUATION PANEL — appears below the chart grid */}
      <EvalPanel />
    </main>
  );
}
