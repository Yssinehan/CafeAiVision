import { createContext, useContext, useEffect, useRef, useState } from 'react';
import { AppState } from 'react-native';

import { api, ApiError, type Health } from './api';

/** Runs `task` now, then every `intervalMs` while the app is in the foreground. */
export function usePolling(task: () => Promise<void> | void, intervalMs: number, key = '') {
  const latest = useRef(task);
  useEffect(() => {
    latest.current = task;
  });
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const run = async () => {
      if (cancelled) return;
      if (AppState.currentState === 'active') {
        try {
          await latest.current();
        } catch {
          // Each screen shows its own error.
        }
      }
      if (!cancelled) timer = setTimeout(run, intervalMs);
    };
    void run();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [intervalMs, key]);
}

export type HealthState = {
  state: 'checking' | 'online' | 'offline' | 'locked';
  model: boolean;
  ready: boolean;
};

export const HealthContext = createContext<HealthState>({ state: 'checking', model: false, ready: false });
export const useHealth = () => useContext(HealthContext);

/** Server status, like the web rail: every 20 s, every 3 s while the model warms up. */
export function useHealthMonitor(): HealthState {
  const [health, setHealth] = useState<HealthState>({ state: 'checking', model: false, ready: false });
  const warming = health.state === 'online' && health.model && !health.ready;
  usePolling(
    async () => {
      try {
        const data = await api<Health>('/api/health');
        const model = Boolean(data.model_available);
        setHealth({ state: 'online', model, ready: model && data.model_ready !== false });
      } catch (error) {
        setHealth({
          state: error instanceof ApiError && error.status === 401 ? 'locked' : 'offline',
          model: false,
          ready: false,
        });
      }
    },
    warming ? 3000 : 20000,
    warming ? 'warming' : 'steady',
  );
  return health;
}
