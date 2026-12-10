import { useCallback, useRef, useState } from 'react';
import { Alert, Pressable, RefreshControl, ScrollView, StyleSheet, Text, View } from 'react-native';
import Svg, { Circle, Defs, LinearGradient as SvgGradient, Stop } from 'react-native-svg';

import { api, errorText, type Connection, type Mapping, type Provider, type Recon, type Summary } from '../api';
import { BarChart } from '../charts';
import { usePolling } from '../hooks';
import {
  ago,
  C,
  classInfo,
  CLASSES,
  compact,
  CONTAINER_LABELS,
  dayFormat,
  money,
  mono,
  num,
  percent,
  plural,
  shortTime,
  TIME_ZONE,
} from '../theme';
import { Banner, BarRow, Btn, Chip, EmptyNote, Kpi, KpiGrid, Meter, Micro, Panel, ScreenHeading, Segmented, Swatch, tap } from '../ui';
import ConnectSheet, { Monogram } from './ConnectSheet';

type Period = 'today' | '24h' | '7d' | '30d';
type Window = '120' | '300' | '600' | '900';

const PERIODS: { value: Period; label: string }[] = [
  { value: 'today', label: 'Aujourd’hui' },
  { value: '24h', label: '24 h' },
  { value: '7d', label: '7 j' },
  { value: '30d', label: '30 j' },
];
const WINDOWS: { value: Window; label: string }[] = [
  { value: '120', label: '± 2 min' },
  { value: '300', label: '± 5 min' },
  { value: '600', label: '± 10 min' },
  { value: '900', label: '± 15 min' },
];
const GAUGE_R = 46;
const GAUGE_C = 2 * Math.PI * GAUGE_R;

export default function Pos({ bottomInset }: { bottomInset: number }) {
  const [period, setPeriod] = useState<Period>('today');
  const [windowS, setWindowS] = useState<Window>('300');
  const [providers, setProviders] = useState<Provider[]>([]);
  const [example, setExample] = useState<unknown>(null);
  const [links, setLinks] = useState<Connection[] | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [recon, setRecon] = useState<Recon | null>(null);
  const [mapping, setMapping] = useState<Mapping | null>(null);
  const [error, setError] = useState('');
  const [refreshing, setRefreshing] = useState(false);
  const [bucket, setBucket] = useState<number | null>(null);
  const [syncing, setSyncing] = useState<string | null>(null);
  const [sheet, setSheet] = useState<{ key: number; provider?: Provider; csvConnection?: string } | null>(null);
  const loadedProviders = useRef(false);

  const load = useCallback(async () => {
    try {
      if (!loadedProviders.current) {
        const data = await api<{ providers: Provider[]; webhook_example: unknown }>('/api/pos/providers');
        setProviders(data.providers);
        setExample(data.webhook_example);
        loadedProviders.current = true;
      }
      const query = `period=${period}&tz=${encodeURIComponent(TIME_ZONE)}`;
      const [l, sm, rc, mp] = await Promise.all([
        api<{ connections: Connection[] }>('/api/pos/connections'),
        api<Summary>(`/api/pos/summary?${query}`),
        api<Recon>(`/api/pos/reconciliation?${query}&window=${windowS}`),
        api<Mapping>('/api/pos/mapping'),
      ]);
      setLinks(l.connections);
      setSummary(sm);
      setRecon(rc);
      setMapping(mp);
      setError('');
    } catch (err) {
      setError(errorText(err, 'Impossible de lire les données de caisse.'));
    }
  }, [period, windowS]);

  usePolling(load, 20000, `${period}-${windowS}`);

  const openSheet = async (provider?: Provider, csvConnection?: string) => {
    if (!loadedProviders.current) await load();
    setSheet({ key: Date.now(), provider, csvConnection });
  };

  const sync = async (connection: Connection) => {
    setSyncing(connection.id);
    try {
      await api(`/api/pos/connections/${encodeURIComponent(connection.id)}/sync`, { method: 'POST' });
      tap('success');
    } catch {
      // The error is stored on the connection and shown on its card.
    }
    setSyncing(null);
    void load();
  };

  const disconnect = (connection: Connection) => {
    Alert.alert(
      `Déconnecter « ${connection.label} » ?`,
      'Sa clé et ses ventes seront effacées de CaféVision. Rien n’est modifié dans la caisse.',
      [
        { text: 'Annuler', style: 'cancel' },
        {
          text: 'Déconnecter',
          style: 'destructive',
          onPress: async () => {
            await api(`/api/pos/connections/${encodeURIComponent(connection.id)}`, { method: 'DELETE' }).catch(() => {});
            void load();
          },
        },
      ],
    );
  };

  const setContainer = async (productKey: string, container: string | null) => {
    tap();
    setMapping((current) =>
      current ? { ...current, products: current.products.map((p) => (p.product_key === productKey ? { ...p, container, source: 'manual' } : p)) } : current,
    );
    try {
      await api('/api/pos/mapping', { method: 'PUT', json: { product_key: productKey, container } });
    } catch {
      // The refresh below restores the server value.
    }
    void load();
  };

  const currency = summary?.currency ?? '';
  const st = summary?.totals;
  const rt = recon?.totals;
  const rate = rt && rt.seen ? rt.matched / rt.seen : null;
  const daily = (recon?.bucket_s ?? 0) >= 86400;
  const timeline = recon?.timeline ?? [];
  const picked = bucket !== null ? timeline[bucket] : null;
  const unmapped = mapping?.products.filter((p) => !p.container).length ?? 0;
  const containerMax = Math.max(1, ...(recon?.by_container ?? []).flatMap((c) => [c.sold_covered, c.seen]));
  const topMax = Math.max(1, ...(summary?.top_products ?? []).map((p) => p.quantity));

  return (
    <>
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
        <ScreenHeading eyebrow="Module 04 · Encaissement" title="Caisse" lede="Vos ventes, rapprochées de ce que voit la caméra." />

        <Segmented
          value={period}
          onChange={(value) => {
            setBucket(null);
            setPeriod(value);
          }}
          options={PERIODS}
        />

        {error ? <Banner text={error} /> : null}

        <Panel
          eyebrow="Liaisons"
          title="Caisses connectées"
          right={links?.length ? <Btn small kind="ghost" icon="plus" label="Ajouter" onPress={() => void openSheet()} /> : null}
        >
          {links && !links.length ? (
            <EmptyNote icon="receipt" title="Aucune caisse connectée" text="Reliez votre caisse pour suivre vos ventes et les comparer aux boissons vues par la caméra.">
              <Btn style={{ alignSelf: 'stretch', marginTop: 6 }} icon="plus" label="Connecter une caisse" onPress={() => void openSheet()} />
            </EmptyNote>
          ) : (
            <View style={{ gap: 10 }}>
              {(links ?? []).map((connection) => {
                const provider = providers.find((p) => p.id === connection.provider) ?? {
                  id: connection.provider,
                  name: connection.provider,
                  kind: connection.provider as Provider['kind'],
                };
                const pulls = provider.kind === 'api';
                const state = connection.last_status;
                const stateText = state === 'ok' ? 'Active' : state === 'error' ? 'En erreur' : pulls ? 'Synchronisation…' : 'En attente de ventes';
                const stateColor = state === 'ok' ? C.good : state === 'error' ? C.bad : C.warn;
                const subtitle = [provider.name !== connection.label ? provider.name : '', connection.account].filter(Boolean).join(' · ');
                return (
                  <View key={connection.id} style={[s.link, state === 'error' && { borderColor: 'rgba(255,107,107,0.35)' }]}>
                    <View style={s.linkHead}>
                      <Monogram provider={provider} size={42} />
                      <View style={{ flex: 1, gap: 2 }}>
                        <Text style={s.linkTitle} numberOfLines={1}>
                          {connection.label}
                        </Text>
                        <Text style={s.linkSub} numberOfLines={1}>
                          {subtitle || provider.name}
                        </Text>
                      </View>
                      <View style={[s.state, { borderColor: `${stateColor}55` }]}>
                        <View style={[s.stateDot, { backgroundColor: stateColor }]} />
                        <Text style={[s.stateText, { color: stateColor }]}>{stateText}</Text>
                      </View>
                    </View>
                    <View style={s.linkMeta}>
                      <Text style={s.metaText}>{plural(connection.sales_lines, 'ligne')} de vente</Text>
                      <Text style={s.metaDot}>·</Text>
                      <Text style={s.metaText}>{connection.last_sync ? `màj ${ago(connection.last_sync)}` : 'aucune vente reçue'}</Text>
                      {connection.key_hint ? (
                        <>
                          <Text style={s.metaDot}>·</Text>
                          <Text style={[s.metaText, { fontFamily: mono }]}>{connection.key_hint}</Text>
                        </>
                      ) : null}
                    </View>
                    {connection.last_error ? <Text style={s.linkError}>{connection.last_error}</Text> : null}
                    <View style={s.linkActions}>
                      {pulls ? (
                        <Btn
                          small
                          kind="ghost"
                          icon="refresh"
                          label={syncing === connection.id ? 'Synchronisation…' : 'Synchroniser'}
                          busy={syncing === connection.id}
                          onPress={() => void sync(connection)}
                        />
                      ) : null}
                      {provider.kind === 'csv' ? (
                        <Btn small kind="ghost" icon="file" label="Importer" onPress={() => void openSheet(provider as Provider, connection.id)} />
                      ) : null}
                      <Btn small kind="danger" icon="unlink" label="Déconnecter" onPress={() => disconnect(connection)} />
                    </View>
                  </View>
                );
              })}
            </View>
          )}
        </Panel>

        <KpiGrid>
          <Kpi
            label="Chiffre d’affaires"
            value={st?.tickets ? money(st.revenue) : '—'}
            unit={st?.tickets ? currency : undefined}
            sub={st?.refunded_lines ? `remboursements déduits (${plural(st.refunded_lines, 'ligne')})` : 'ventes encaissées'}
          />
          <Kpi
            label="Tickets"
            value={compact(st?.tickets)}
            accent={C.cyan}
            sub={
              st?.cancelled_lines
                ? `${plural(st.cancelled_lines, 'ligne annulée', 'lignes annulées')} exclue${st.cancelled_lines > 1 ? 's' : ''}`
                : 'ventes distinctes'
            }
          />
          <Kpi label="Panier moyen" value={st?.average_ticket == null ? '—' : money(st.average_ticket)} unit={st?.average_ticket == null ? undefined : currency} accent={C.cyan} sub="par ticket" />
          <Kpi
            label="Boissons vendues"
            value={compact(rt?.sold_units)}
            sub={rt?.unmapped_units ? `+ ${plural(rt.unmapped_units, 'unité')} à classer` : 'tasses · bouteilles · verres'}
          />
        </KpiGrid>

        <Panel eyebrow="Caisse × caméra" title="Ventes et passages filmés">
          <View style={s.legend}>
            <Chip color={C.sold} label="Vendues" />
            <Chip color={C.seen} label="Vues par la caméra" />
            <View style={s.coverageKey}>
              <View style={s.coverageSwatch} />
              <Text style={s.coverageText}>Caméra active</Text>
            </View>
          </View>
          <View style={s.inspector}>
            {picked ? (
              <>
                <Text style={s.inspectTime}>
                  {daily
                    ? dayFormat.format(new Date(picked.ts * 1000))
                    : `${shortTime.format(new Date(picked.ts * 1000))} – ${shortTime.format(new Date((picked.ts + (recon?.bucket_s ?? 0)) * 1000))}`}
                </Text>
                <Text style={s.inspectText}>
                  <Text style={{ color: C.sold, fontWeight: '700' }}>{num(picked.sold)}</Text> vendue{picked.sold > 1 ? 's' : ''} ·{' '}
                  <Text style={{ color: C.seen, fontWeight: '700' }}>{num(picked.seen)}</Text> vue{picked.seen > 1 ? 's' : ''} ·{' '}
                  {picked.camera_minutes ? `caméra ${num(picked.camera_minutes)} min` : 'caméra éteinte'}
                </Text>
              </>
            ) : (
              <Text style={s.inspectHint}>Touchez une colonne pour le détail.</Text>
            )}
          </View>
          <BarChart
            series={[
              { key: 'sold', color: C.sold, values: timeline.map((d) => d.sold) },
              { key: 'seen', color: C.seen, values: timeline.map((d) => d.seen) },
            ]}
            coverage={recon ? timeline.map((d) => Math.min(1, d.camera_minutes / (recon.bucket_s / 60))) : undefined}
            height={190}
            selected={bucket}
            onSelect={setBucket}
            tickText={(i) => {
              const date = new Date((timeline[i]?.ts ?? 0) * 1000);
              return daily ? dayFormat.format(date).replace('.', '') : `${String(date.getHours()).padStart(2, '0')} h`;
            }}
          />
        </Panel>

        <Panel eyebrow="Rapprochement" title="Ce que la caméra confirme" glow="cyan">
          <View style={s.reconTop}>
            <View style={s.gauge}>
              <Svg width={120} height={120} viewBox="0 0 120 120">
                <Defs>
                  <SvgGradient id="gauge" x1="0" y1="0" x2="1" y2="1">
                    <Stop offset="0" stopColor={C.cyan} />
                    <Stop offset="1" stopColor={C.amber} />
                  </SvgGradient>
                </Defs>
                <Circle cx={60} cy={60} r={GAUGE_R} stroke="rgba(255,236,210,0.07)" strokeWidth={10} fill="none" />
                <Circle
                  cx={60}
                  cy={60}
                  r={GAUGE_R}
                  stroke="url(#gauge)"
                  strokeWidth={10}
                  fill="none"
                  strokeLinecap="round"
                  strokeDasharray={`${GAUGE_C} ${GAUGE_C}`}
                  strokeDashoffset={GAUGE_C * (1 - (rate ?? 0))}
                  transform="rotate(-90 60 60)"
                />
              </Svg>
              <View style={s.gaugeCenter}>
                <Text style={s.gaugeValue}>{rate === null ? '—' : percent(rate)}</Text>
                <Text style={s.gaugeLabel}>rapprochés</Text>
              </View>
            </View>
            <View style={s.reconStats}>
              <Stat label="Rapprochées" value={rt?.matched} color={C.good} />
              <Stat label="Vues sans vente" value={rt?.seen_without_sale} color={C.warn} />
              <Stat label="Vendues non vues" value={rt?.sales_without_seen} color={C.amberHi} />
              <Stat label="Hors caméra" value={rt?.sales_outside_camera} color={C.text3} />
            </View>
          </View>

          <View style={{ gap: 6 }}>
            <Micro>Fenêtre de rapprochement</Micro>
            <Segmented
              small
              value={windowS}
              onChange={(value) => {
                setBucket(null);
                setWindowS(value);
              }}
              options={WINDOWS}
            />
          </View>

          <View style={{ gap: 10 }}>
            {(recon?.by_container ?? []).map((c) => {
              const info = classInfo(c.container);
              return (
                <View key={c.container} style={s.pair}>
                  <View style={s.pairLabel}>
                    <Swatch color={info.color} />
                    <Text style={s.pairName}>{info.label}</Text>
                  </View>
                  <View style={{ flex: 1, gap: 4 }}>
                    <Meter ratio={c.sold_covered / containerMax} color={C.sold} height={6} />
                    <Meter ratio={c.seen / containerMax} color={C.seen} height={6} />
                  </View>
                  <Text style={s.pairValue}>
                    {c.sold_covered} / {c.seen}
                  </Text>
                </View>
              );
            })}
          </View>

          {recon ? (
            <Text style={s.warning}>
              {rt && (rt.seen || rt.sold_units_covered)
                ? recon.warning
                : 'Le rapprochement démarre dès que des ventes arrivent pendant que le live tracking filme le comptoir. Les ventes faites caméra éteinte sont comptées à part.'}
            </Text>
          ) : null}

          {recon?.review.length ? (
            <View style={s.review}>
              <Micro color={C.warn}>À vérifier</Micro>
              {recon.review
                .slice()
                .reverse()
                .map((r, i) => (
                  <View key={`${r.ts}-${i}`} style={s.reviewItem}>
                    <Text style={s.reviewTime}>{shortTime.format(new Date(r.ts * 1000))}</Text>
                    <Chip color={classInfo(r.container).color} label={classInfo(r.container).label} />
                    <Text style={s.reviewText}>{r.comment}</Text>
                  </View>
                ))}
            </View>
          ) : null}
        </Panel>

        <Panel
          eyebrow="Correspondance"
          title="Produits → contenants"
          right={unmapped ? <Chip tone="amber" label={`${unmapped} à classer`} /> : null}
        >
          {mapping && !mapping.products.length ? (
            <EmptyNote text="Les produits vendus apparaîtront ici dès les premières ventes." />
          ) : (
            <View style={{ gap: 10 }}>
              {(mapping?.products ?? []).map((p) => (
                <View key={p.product_key} style={[s.product, !p.container && s.productUnmapped]}>
                  <View style={s.productHead}>
                    <Text style={s.productName} numberOfLines={1}>
                      {p.product}
                    </Text>
                    {p.source === 'auto' ? <Text style={s.auto}>auto</Text> : null}
                    <Text style={s.productQty}>× {num(p.quantity)}</Text>
                  </View>
                  <View style={s.containerRow}>
                    {(mapping?.containers ?? []).map((c) => {
                      const on = p.container === c;
                      const color = CLASSES[c]?.color ?? C.other;
                      return (
                        <Pressable
                          key={c}
                          onPress={() => void setContainer(p.product_key, on ? null : c)}
                          style={[s.containerChip, on && { borderColor: color, backgroundColor: `${color}22` }]}
                          accessibilityRole="radio"
                          accessibilityState={{ checked: on }}
                        >
                          {c !== 'ignore' ? <Swatch color={color} size={7} /> : null}
                          <Text style={[s.containerText, on && { color: C.text }]}>{CONTAINER_LABELS[c] ?? c}</Text>
                        </Pressable>
                      );
                    })}
                  </View>
                </View>
              ))}
            </View>
          )}
        </Panel>

        <Panel eyebrow="Encaissements" title="Derniers tickets">
          {summary && !summary.recent_tickets.length ? (
            <EmptyNote text="Aucun ticket sur la période." />
          ) : (
            <View>
              {(summary?.recent_tickets ?? []).map((ticket, index) => {
                const items = ticket.items.map((i) => `${num(i.quantity)} × ${i.product}`).join(', ');
                const status =
                  ticket.status === 'refunded' ? ' · remboursé' : ticket.status === 'cancelled' ? ' · annulé' : ticket.status === 'open' ? ' · ouvert' : '';
                const negative = ticket.status === 'refunded' || ticket.status === 'cancelled';
                return (
                  <View key={`${ticket.ticket}-${ticket.ts}-${index}`} style={[s.ticket, index > 0 && s.ticketBorder]}>
                    <Text style={s.ticketTime}>{shortTime.format(new Date(ticket.ts * 1000))}</Text>
                    <View style={{ flex: 1, gap: 2 }}>
                      <Text style={s.ticketItems} numberOfLines={2}>
                        {items}
                      </Text>
                      <Text style={s.ticketMeta} numberOfLines={1}>
                        #{ticket.ticket} · {ticket.source}
                        {status}
                      </Text>
                    </View>
                    <Text style={[s.ticketTotal, negative && s.ticketRefunded]}>{`${money(ticket.total)} ${currency}`.trim()}</Text>
                  </View>
                );
              })}
            </View>
          )}
        </Panel>

        <Panel eyebrow="Palmarès" title="Meilleures ventes">
          {summary && !summary.top_products.length ? (
            <EmptyNote text="Les meilleures ventes apparaîtront ici." />
          ) : (
            <View style={{ gap: 4 }}>
              {(summary?.top_products ?? []).map((p) => {
                const color = p.container && CLASSES[p.container] ? CLASSES[p.container].color : C.other;
                return <BarRow key={p.product_key} label={p.product} color={color} ratio={p.quantity / topMax} value={num(p.quantity)} />;
              })}
            </View>
          )}
        </Panel>

        <Text style={s.footer}>Fuseau {TIME_ZONE} · actualisation toutes les 20 s</Text>
      </ScrollView>

      {sheet ? (
        <ConnectSheet
          key={sheet.key}
          visible
          providers={providers}
          example={example}
          initial={sheet}
          onClose={() => {
            setSheet(null);
            void load();
          }}
        />
      ) : null}
    </>
  );
}

function Stat({ label, value, color }: { label: string; value: number | undefined; color: string }) {
  return (
    <View style={s.stat}>
      <View style={[s.statBar, { backgroundColor: color }]} />
      <Text style={s.statValue}>{value === undefined ? '—' : num(value)}</Text>
      <Text style={s.statLabel} numberOfLines={1}>
        {label}
      </Text>
    </View>
  );
}

const s = StyleSheet.create({
  content: { padding: 16, gap: 14 },
  link: {
    padding: 12,
    gap: 10,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: C.edge,
    backgroundColor: 'rgba(255,236,210,0.025)',
  },
  linkHead: { flexDirection: 'row', alignItems: 'center', gap: 12 },
  linkTitle: { color: C.text, fontSize: 15, fontWeight: '700' },
  linkSub: { color: C.text3, fontSize: 12 },
  state: { flexDirection: 'row', alignItems: 'center', gap: 5, borderWidth: 1, borderRadius: 999, paddingHorizontal: 8, paddingVertical: 3 },
  stateDot: { width: 6, height: 6, borderRadius: 3 },
  stateText: { fontSize: 11, fontWeight: '700' },
  linkMeta: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', gap: 6 },
  metaText: { color: C.text3, fontSize: 12 },
  metaDot: { color: C.text3, fontSize: 12 },
  linkError: { color: C.bad, fontSize: 12, lineHeight: 17 },
  linkActions: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  legend: { flexDirection: 'row', flexWrap: 'wrap', gap: 6, alignItems: 'center' },
  coverageKey: { flexDirection: 'row', alignItems: 'center', gap: 6, paddingHorizontal: 6 },
  coverageSwatch: { width: 14, height: 5, borderRadius: 2, backgroundColor: C.cyan, opacity: 0.85 },
  coverageText: { color: C.text2, fontSize: 12, fontWeight: '600' },
  inspector: { minHeight: 22, gap: 2 },
  inspectTime: { color: C.amberHi, fontFamily: mono, fontSize: 12 },
  inspectText: { color: C.text2, fontSize: 13 },
  inspectHint: { color: C.text3, fontSize: 12 },
  reconTop: { flexDirection: 'row', alignItems: 'center', gap: 14 },
  gauge: { width: 120, height: 120, alignItems: 'center', justifyContent: 'center' },
  gaugeCenter: { position: 'absolute', alignItems: 'center' },
  gaugeValue: { color: C.text, fontSize: 24, fontWeight: '300', fontVariant: ['tabular-nums'] },
  gaugeLabel: { color: C.text3, fontSize: 10, fontFamily: mono, letterSpacing: 1, textTransform: 'uppercase' },
  reconStats: { flex: 1, flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  stat: { flexBasis: '45%', flexGrow: 1, gap: 2, paddingLeft: 9 },
  statBar: { position: 'absolute', left: 0, top: 3, bottom: 3, width: 2, borderRadius: 1 },
  statValue: { color: C.text, fontSize: 20, fontWeight: '300', fontVariant: ['tabular-nums'] },
  statLabel: { color: C.text3, fontSize: 11 },
  pair: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  pairLabel: { width: 88, flexDirection: 'row', alignItems: 'center', gap: 7 },
  pairName: { color: C.text2, fontSize: 13 },
  pairValue: { color: C.text, fontFamily: mono, fontSize: 12, minWidth: 50, textAlign: 'right' },
  warning: { color: C.text3, fontSize: 12, lineHeight: 18 },
  review: {
    gap: 8,
    padding: 12,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: 'rgba(242,179,61,0.25)',
    backgroundColor: 'rgba(242,179,61,0.05)',
  },
  reviewItem: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', gap: 8 },
  reviewTime: { color: C.text3, fontFamily: mono, fontSize: 11 },
  reviewText: { color: C.text2, fontSize: 12, flexBasis: '100%' },
  product: { gap: 8, padding: 11, borderRadius: 14, borderWidth: 1, borderColor: C.edge, backgroundColor: 'rgba(255,236,210,0.02)' },
  productUnmapped: { borderColor: 'rgba(232,163,61,0.35)', backgroundColor: 'rgba(232,163,61,0.04)' },
  productHead: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  productName: { color: C.text, fontSize: 14, fontWeight: '600', flexShrink: 1 },
  auto: {
    color: C.cyan,
    fontFamily: mono,
    fontSize: 10,
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.35)',
    borderRadius: 6,
    paddingHorizontal: 5,
    paddingVertical: 1,
  },
  productQty: { color: C.text3, fontFamily: mono, fontSize: 12, marginLeft: 'auto' },
  containerRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  containerChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: C.edgeStrong,
  },
  containerText: { color: C.text3, fontSize: 12, fontWeight: '600' },
  ticket: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingVertical: 10 },
  ticketBorder: { borderTopWidth: StyleSheet.hairlineWidth, borderTopColor: C.edge },
  ticketTime: { color: C.text3, fontFamily: mono, fontSize: 11, width: 42 },
  ticketItems: { color: C.text, fontSize: 13 },
  ticketMeta: { color: C.text3, fontSize: 11 },
  ticketTotal: { color: C.amberHi, fontFamily: mono, fontSize: 13, fontWeight: '700' },
  ticketRefunded: { color: C.text3, textDecorationLine: 'line-through' },
  footer: { color: C.text3, fontSize: 11, textAlign: 'center', fontFamily: mono },
});
