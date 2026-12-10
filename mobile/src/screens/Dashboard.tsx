import { useCallback, useState } from 'react';
import { RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';

import { api, API_HOST, errorText, type Stats } from '../api';
import { BarChart } from '../charts';
import { useHealth, usePolling } from '../hooks';
import { Banner, BarRow, Chip, Dot, EmptyNote, Kpi, KpiGrid, Micro, Panel, Row, ScreenHeading, Segmented } from '../ui';
import { C, classInfo, compact, duration, mono, MODEL_CLASSES, num, percent, shortTime, timeFormat } from '../theme';

export default function Dashboard({ bottomInset }: { bottomInset: number }) {
  const health = useHealth();
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState('');
  const [refreshing, setRefreshing] = useState(false);
  const [minute, setMinute] = useState<number | null>(null);
  const [classView, setClassView] = useState<'count' | 'confidence'>('count');

  const load = useCallback(async () => {
    try {
      setStats(await api<Stats>('/api/stats'));
      setError('');
    } catch (err) {
      setError(errorText(err, 'Impossible de lire les statistiques.'));
    }
  }, []);

  usePolling(load, 5000);

  const t = stats?.totals;
  const timeline = stats?.timeline ?? [];
  const picked = minute !== null ? timeline[minute] : null;
  const byName = new Map((stats?.classes ?? []).map((c) => [c.class_name, c]));
  const names = [...new Set([...MODEL_CLASSES, ...(stats?.classes ?? []).map((c) => c.class_name)])];
  const rows = names.map((name) => byName.get(name) ?? { class_name: name, count: 0, mean_confidence: null });
  const maxCount = Math.max(1, ...rows.map((r) => r.count));
  const activeMinutes = timeline.filter((d) => d.frames).length;

  return (
    <ScrollView
      contentContainerStyle={[s.content, { paddingBottom: bottomInset + 24 }]}
      refreshControl={
        <RefreshControl
          refreshing={refreshing}
          tintColor={C.amber}
          colors={[C.amber]}
          progressBackgroundColor={C.surface}
          onRefresh={async () => {
            setRefreshing(true);
            await load();
            setRefreshing(false);
          }}
        />
      }
    >
      <ScreenHeading eyebrow="Module 01 · Supervision" title="Tableau de bord" lede="Activité du modèle de vision, en direct." />

      {error ? <Banner text={error} /> : null}

      <KpiGrid>
        <Kpi
          label="Analyses"
          value={compact(t?.analyses)}
          sub={t ? `${num(t.photo_analyses)} photo${t.photo_analyses > 1 ? 's' : ''} · ${num(t.live_frames)} live` : 'photos et images live'}
        />
        <Kpi
          label="Contenants"
          value={compact(t?.objects)}
          accent={C.cyan}
          sub={t?.analyses ? `${(t.objects / t.analyses).toFixed(1).replace('.', ',')} par image en moyenne` : 'toutes sources'}
        />
        <Kpi
          label="Latence"
          value={t?.latency_p50_ms == null ? '—' : String(Math.round(t.latency_p50_ms))}
          unit="ms"
          accent={C.cyan}
          sub={t?.latency_p95_ms == null ? 'médiane · p95' : `médiane · p95 ${Math.round(t.latency_p95_ms)} ms`}
        />
        <Kpi
          label="Confiance"
          value={t?.mean_confidence == null ? '—' : String(Math.round(t.mean_confidence * 100))}
          unit="%"
          sub="moyenne des détections"
        />
      </KpiGrid>

      <Panel
        eyebrow="60 dernières minutes"
        title="Flux d’analyse"
        right={<Chip label={`${activeMinutes} min actives`} tone={activeMinutes ? 'cyan' : undefined} />}
      >
        <View style={s.inspector}>
          {picked ? (
            <>
              <Text style={s.inspectTime}>{shortTime.format(new Date(picked.minute_ts * 1000))}</Text>
              <Text style={s.inspectText}>
                <Text style={s.inspectStrong}>{num(picked.frames)}</Text> image{picked.frames > 1 ? 's' : ''} ·{' '}
                <Text style={s.inspectStrong}>{num(picked.objects)}</Text> contenant{picked.objects > 1 ? 's' : ''}
              </Text>
            </>
          ) : (
            <Text style={s.inspectHint}>Touchez une barre pour le détail de la minute.</Text>
          )}
        </View>
        <BarChart
          series={[{ key: 'frames', color: C.amber, values: timeline.map((d) => d.frames) }]}
          height={170}
          selected={minute}
          onSelect={setMinute}
          nowLine
          ticks={
            timeline.length
              ? [
                  { index: 0, text: '−60 min', anchor: 'start' },
                  { index: Math.floor(timeline.length / 2), text: '−30 min' },
                  { index: timeline.length - 1, text: 'maintenant', anchor: 'end' },
                ]
              : []
          }
        />
      </Panel>

      <Panel
        eyebrow="Classes du modèle"
        title="Répartition"
        right={
          <View style={{ width: 168 }}>
            <Segmented
              small
              value={classView}
              onChange={setClassView}
              options={[
                { value: 'count', label: 'Volume' },
                { value: 'confidence', label: 'Confiance' },
              ]}
            />
          </View>
        }
      >
        <View style={{ gap: 4 }}>
          {rows.map((row) => {
            const info = classInfo(row.class_name);
            return classView === 'count' ? (
              <BarRow key={row.class_name} label={info.label} swatch={info.color} color={info.color} ratio={row.count / maxCount} value={num(row.count)} />
            ) : (
              <BarRow
                key={row.class_name}
                label={info.label}
                swatch={info.color}
                color={info.color}
                ratio={row.mean_confidence ?? 0}
                value={row.mean_confidence == null ? '—' : percent(row.mean_confidence)}
              />
            );
          })}
        </View>
      </Panel>

      <Panel eyebrow="Analyse photo" title="Dernières images">
        {stats && !stats.recent.length ? (
          <EmptyNote icon="photo" text="Aucune photo analysée pour l’instant. Les analyses apparaîtront ici en temps réel." />
        ) : (
          <View>
            {(stats?.recent ?? []).map((item, index) => {
              const counts = new Map<string, number>();
              for (const d of item.detections) counts.set(d.class_name, (counts.get(d.class_name) ?? 0) + 1);
              return (
                <View key={`${item.ts}-${index}`} style={[s.feedItem, index > 0 && s.feedBorder]}>
                  <Text style={s.feedTime}>{timeFormat.format(new Date(item.ts * 1000))}</Text>
                  <View style={s.feedChips}>
                    {counts.size ? (
                      [...counts].map(([name, count]) => (
                        <Chip key={name} color={classInfo(name).color} label={`${count} × ${classInfo(name).label}`} />
                      ))
                    ) : (
                      <Chip label="Aucun contenant" />
                    )}
                  </View>
                  <Text style={s.feedLatency}>{Math.round(item.latency_ms)} ms</Text>
                </View>
              );
            })}
          </View>
        )}
      </Panel>

      <Panel eyebrow="Système" title="Vision Core" glow="amber">
        <View style={s.coreHead}>
          <Dot state={health.state === 'offline' ? 'bad' : !health.model ? 'warn' : health.ready ? 'good' : 'warn'} />
          <Text style={s.coreModel}>
            {health.state === 'offline'
              ? 'Serveur hors ligne'
              : health.state === 'locked'
                ? 'Accès refusé'
                : !health.model
                  ? 'Checkpoint introuvable'
                  : health.ready
                    ? 'YOLO · beverage_v1 — prêt'
                    : 'YOLO · beverage_v1 — préchauffage…'}
          </Text>
        </View>
        <View>
          <Row label="Serveur" value={API_HOST} mono />
          <Row label="Disponibilité" value={stats ? duration(stats.uptime_s) : '—'} />
          <Row label="Historique" value={stats ? (stats.persistent ? 'Persistant (30 jours)' : 'En mémoire (session)') : '—'} />
          <Row label="Classes" value="Tasse · Bouteille · Verre" />
        </View>
        <Micro>Les images sont analysées en mémoire, jamais enregistrées.</Micro>
      </Panel>
    </ScrollView>
  );
}

const s = StyleSheet.create({
  content: { padding: 16, gap: 14 },
  inspector: { minHeight: 22, flexDirection: 'row', alignItems: 'center', gap: 10 },
  inspectTime: { color: C.amberHi, fontFamily: mono, fontSize: 12 },
  inspectText: { color: C.text2, fontSize: 13 },
  inspectStrong: { color: C.text, fontWeight: '700' },
  inspectHint: { color: C.text3, fontSize: 12 },
  feedItem: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingVertical: 10 },
  feedBorder: { borderTopWidth: StyleSheet.hairlineWidth, borderTopColor: C.edge },
  feedTime: { color: C.text3, fontFamily: mono, fontSize: 11, width: 62 },
  feedChips: { flex: 1, flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  feedLatency: { color: C.cyan, fontFamily: mono, fontSize: 11 },
  coreHead: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  coreModel: { color: C.text, fontSize: 14, fontWeight: '600', flex: 1 },
});
