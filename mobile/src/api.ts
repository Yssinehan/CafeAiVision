import Constants from 'expo-constants';
import { fetch } from 'expo/fetch';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.status = status;
  }
}

function resolveApiUrl() {
  const configured = process.env.EXPO_PUBLIC_CAFEVISION_API_URL?.trim();
  if (configured) return configured.replace(/\/+$/, '');
  const hostUri = Constants.expoConfig?.hostUri;
  if (!hostUri) return '';
  try {
    const { hostname } = new URL(`http://${hostUri}`);
    return `http://${hostname}:8000`;
  } catch {
    return '';
  }
}

export const API_URL = resolveApiUrl();

/** Host shown in the interface. Never shows the access token. */
export const API_HOST = (() => {
  try {
    return new URL(API_URL).host;
  } catch {
    return '—';
  }
})();

const TOKEN = process.env.EXPO_PUBLIC_CAFEVISION_API_TOKEN?.trim() ?? '';
export const HAS_TOKEN = Boolean(TOKEN);

export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return TOKEN ? { ...extra, Authorization: `Bearer ${TOKEN}` } : { ...extra };
}

type ApiInit = {
  method?: 'GET' | 'POST' | 'PUT' | 'DELETE';
  json?: unknown;
  body?: FormData;
  signal?: AbortSignal;
};

export const UNREACHABLE = 'Serveur CaféVision injoignable. Vérifiez le Wi-Fi et que le serveur est lancé.';

export async function api<T>(path: string, init: ApiInit = {}): Promise<T> {
  if (!API_URL) throw new ApiError('Adresse du serveur CaféVision introuvable. Ouvrez l’app depuis Expo.');
  const hasJson = init.json !== undefined;
  const method = init.method ?? (hasJson || init.body ? 'POST' : 'GET');
  let response: Response;
  try {
    response = (await fetch(`${API_URL}${path}`, {
      method,
      headers: authHeaders(hasJson ? { 'Content-Type': 'application/json' } : {}),
      body: hasJson ? JSON.stringify(init.json) : init.body,
      signal: init.signal,
    })) as unknown as Response;
  } catch (error) {
    if (init.signal?.aborted) throw error;
    throw new ApiError(UNREACHABLE);
  }
  if (response.status === 401) throw new ApiError('Clé d’accès refusée par le serveur.', 401);
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    throw new ApiError(
      typeof payload?.detail === 'string' ? payload.detail : `Erreur serveur (${response.status}).`,
      response.status,
    );
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function errorText(error: unknown, fallback: string) {
  return error instanceof Error && error.message ? error.message : fallback;
}

/* ——— Payloads ——— */

export type Detection = {
  class_name: string;
  confidence: number;
  box: [number, number, number, number];
};

export type DetectResponse = {
  detections: Detection[];
  image_width: number;
  image_height: number;
  inference_ms?: number;
  annotated_image?: string;
};

export type Health = { model_available?: boolean; model_ready?: boolean };

export type Stats = {
  uptime_s: number;
  persistent: boolean;
  totals: {
    analyses: number;
    photo_analyses: number;
    live_frames: number;
    objects: number;
    mean_confidence: number | null;
    latency_p50_ms: number | null;
    latency_p95_ms: number | null;
  };
  classes: { class_name: string; count: number; mean_confidence: number | null }[];
  timeline: { minute_ts: number; frames: number; objects: number }[];
  recent: {
    ts: number;
    latency_ms: number;
    objects: number;
    detections: { class_name: string; confidence: number }[];
  }[];
};

export type ProviderField = {
  key: string;
  label: string;
  secret: boolean;
  required: boolean;
  placeholder: string;
  help: string;
};

export type Provider = {
  id: string;
  name: string;
  kind: 'api' | 'webhook' | 'csv';
  docs_url?: string;
  key_help: string;
  fields: ProviderField[];
};

export type Connection = {
  id: string;
  provider: string;
  label: string;
  account?: string;
  last_status?: string;
  last_error?: string;
  last_sync?: number | null;
  sales_lines: number;
  key_hint?: string;
};

export type Summary = {
  currency?: string;
  totals: {
    revenue: number;
    tickets: number;
    average_ticket: number | null;
    refunded_lines: number;
    cancelled_lines: number;
  };
  recent_tickets: {
    ts: number;
    ticket: string;
    source: string;
    status: string;
    total: number;
    items: { product: string; quantity: number }[];
  }[];
  top_products: { product: string; product_key: string; quantity: number; container: string | null }[];
};

export type Recon = {
  bucket_s: number;
  warning: string;
  totals: {
    sold_units: number;
    unmapped_units: number;
    sold_units_covered: number;
    seen: number;
    matched: number;
    seen_without_sale: number;
    sales_without_seen: number;
    sales_outside_camera: number;
  };
  by_container: { container: string; sold: number; sold_covered: number; seen: number; matched: number }[];
  review: { ts: number; container: string; comment: string }[];
  timeline: { ts: number; sold: number; seen: number; camera_minutes: number }[];
};

export type Mapping = {
  containers: string[];
  products: { product: string; product_key: string; quantity: number; container: string | null; source?: string }[];
};
