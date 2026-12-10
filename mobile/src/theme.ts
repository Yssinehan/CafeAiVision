import { Platform } from 'react-native';

/* Same direction as the web Vision Core: a control room in espresso black.
   Crema amber marks the brand and actions; cyan marks the machine (live signal,
   scanning). Data colours are the validated set used on the web (#13110f). */
export const C = {
  bg: '#0a0908',
  surface: '#13110f',
  panel: 'rgba(24, 21, 18, 0.9)',
  panelSoft: 'rgba(255, 236, 210, 0.035)',
  edge: 'rgba(255, 236, 210, 0.08)',
  edgeStrong: 'rgba(255, 236, 210, 0.15)',
  grid: 'rgba(255, 236, 210, 0.06)',
  text: '#f4eee5',
  text2: '#b0a79a',
  text3: '#7a7268',
  amber: '#e8a33d',
  amberHi: '#f6c47c',
  amberDeep: '#c9801f',
  amberGlow: 'rgba(232, 163, 61, 0.32)',
  amberTint: 'rgba(232, 163, 61, 0.12)',
  cyan: '#5fd4e6',
  cyanGlow: 'rgba(95, 212, 230, 0.3)',
  cyanTint: 'rgba(95, 212, 230, 0.1)',
  good: '#3fcf8e',
  warn: '#f2b33d',
  bad: '#ff6b6b',
  badTint: 'rgba(255, 107, 107, 0.1)',
  sold: '#d18a2a',
  seen: '#22a9be',
  other: '#8c857b',
  ink: '#1a1208',
};

export const mono = Platform.select({ ios: 'Menlo', android: 'monospace', default: 'monospace' });

export type ClassName = 'cup' | 'bottle' | 'glass' | 'wine glass';

export const CLASSES: Record<string, { label: string; color: string; feminine?: boolean }> = {
  cup: { label: 'Tasse', color: '#cf8a2e', feminine: true },
  bottle: { label: 'Bouteille', color: '#17a5b6', feminine: true },
  glass: { label: 'Verre', color: '#9a84f0' },
  'wine glass': { label: 'Verre à vin', color: '#e0508c' },
};
export const MODEL_CLASSES = ['cup', 'bottle', 'glass'];

export function classInfo(name: string) {
  return CLASSES[name] ?? { label: name, color: C.other };
}

export const CONTAINER_LABELS: Record<string, string> = {
  cup: 'Tasse',
  bottle: 'Bouteille',
  glass: 'Verre',
  ignore: 'Pas une boisson',
};

/* ——— Formatting (fr-FR, like the web) ——— */

const numberFormat = new Intl.NumberFormat('fr-FR');
const moneyFormat = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
export const timeFormat = new Intl.DateTimeFormat('fr-FR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
export const shortTime = new Intl.DateTimeFormat('fr-FR', { hour: '2-digit', minute: '2-digit' });
export const dayFormat = new Intl.DateTimeFormat('fr-FR', { weekday: 'short', day: 'numeric', month: 'short' });
export const TIME_ZONE = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';

export function num(value: number) {
  return numberFormat.format(value);
}

export function compact(value: number | null | undefined) {
  if (value === null || value === undefined) return '—';
  if (value >= 1e6) return `${(value / 1e6).toFixed(1).replace('.', ',')} M`;
  if (value >= 1e5) return `${Math.round(value / 1e3)} k`;
  return numberFormat.format(value);
}

export function percent(value: number) {
  return `${Math.round(value * 100)} %`;
}

export function money(value: number | null | undefined) {
  return value === null || value === undefined ? '—' : moneyFormat.format(value);
}

export function plural(count: number, singular: string, pluralForm = `${singular}s`) {
  return `${numberFormat.format(count)} ${count > 1 ? pluralForm : singular}`;
}

export function duration(seconds: number) {
  if (!Number.isFinite(seconds)) return '—';
  const minutes = Math.floor(seconds / 60);
  if (minutes < 1) return 'moins d’une minute';
  const hours = Math.floor(minutes / 60);
  if (hours < 1) return `${minutes} min`;
  const days = Math.floor(hours / 24);
  if (days < 1) return `${hours} h ${String(minutes % 60).padStart(2, '0')} min`;
  return `${days} j ${hours % 24} h`;
}

export function ago(ts: number | null | undefined) {
  if (!ts) return 'jamais';
  const seconds = Math.max(0, Date.now() / 1000 - ts);
  if (seconds < 60) return 'à l’instant';
  if (seconds < 3600) return `il y a ${Math.floor(seconds / 60)} min`;
  if (seconds < 86400) return `il y a ${Math.floor(seconds / 3600)} h`;
  return `le ${dayFormat.format(new Date(ts * 1000))}`;
}

export function niceCeil(value: number) {
  const exponent = 10 ** Math.floor(Math.log10(value));
  const fraction = value / exponent;
  const nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 4 ? 4 : fraction <= 5 ? 5 : 10;
  return Math.max(2, nice * exponent);
}

export function hueOf(text: string) {
  let hash = 0;
  for (const char of text) hash = (hash * 31 + char.charCodeAt(0)) % 360;
  return hash;
}
