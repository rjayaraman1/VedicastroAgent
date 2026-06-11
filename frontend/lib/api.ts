import type {
  AnalyzeResponse,
  BirthInput,
  ChartResponse,
  ChatRequest,
  ChatResponse,
  EvalResponse,
  ReadingResponse,
} from './types';

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://127.0.0.1:8000';

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Request failed (${response.status}): ${text}`);
  }

  return response.json() as Promise<T>;
}

export function getChart(input: BirthInput) {
  return postJson<ChartResponse>('/api/chart', input);
}

export function getReading(input: BirthInput) {
  return postJson<ReadingResponse>('/api/reading', input);
}

export function analyze(input: BirthInput) {
  return postJson<AnalyzeResponse>('/api/analyze', input);
}

export function chatMessage(req: ChatRequest) {
  return postJson<ChatResponse>('/api/chat', req);
}

export function runEval() {
  return postJson<EvalResponse>('/api/evaluate', {});
}
