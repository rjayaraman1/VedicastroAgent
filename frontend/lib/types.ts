export type BirthInput = {
  name: string;
  birth_date: string;
  birth_time: string;
  birth_place: string;
  timezone: string;
};

export type PlanetPlacement = {
  body: string;
  degree: number;
  sign: string;
  house: number;
};

export type ChartResponse = {
  profile: Record<string, string>;
  placements: PlanetPlacement[];
  house_labels: string[];
};

export type ReadingSection = {
  heading: string;
  body: string;
};

export type ReadingResponse = {
  headline: string;
  summary: string;
  sections: ReadingSection[];
  source_passages: string[];
  prompt?: string | null;
};

export type AnalyzeResponse = {
  chart: ChartResponse;
  reading: ReadingResponse;
};

export type ChatRequest = {
  message: string;
  session_id: string;
  chart_summary: string | null;
};

export type ChatResponse = {
  answer: string;
  sources: string[];
  session_id: string;
};

export type EvalRow = {
  question: string;
  answer: string;
  relevance: number | null;
  quality: number | null;
};

export type EvalResponse = {
  status: 'ok' | 'no_data' | 'error';
  message?: string;
  examples_count?: number;
  dataset_url?: string;
  scores?: { relevance: number; quality: number };
  rows?: EvalRow[];
};
