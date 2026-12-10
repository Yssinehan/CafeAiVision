import { CameraView, useCameraPermissions } from 'expo-camera';
import { File } from 'expo-file-system';
import { fetch } from 'expo/fetch';
import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, AppState, Platform, ScrollView, StyleSheet, Switch, Text, View } from 'react-native';

import { api, ApiError, API_URL, errorText, type DetectResponse } from '../api';
import { useHealth } from '../hooks';
import { C, classInfo, mono, MODEL_CLASSES, num, percent, timeFormat } from '../theme';
import { Tracker, type Track, type TrackEvent } from '../tracker';
import { Banner, Btn, Dot, EmptyNote, Icon, IconBtn, Micro, Panel, ScreenHeading, Slider, Swatch, tap } from '../ui';
import { Corners, DetectionBox, placeBox } from '../vision';

type Status = { kind: 'idle' | 'warming' | 'empty' | 'tracking' | 'error'; title: string; sub: string };
type LogEntry = { key: string; type: TrackEvent['type']; className: string; trackId: number; confidence: number; time: string };
type Hud = { fps: number; latency: number; inference: number | null; resolution: string; frames: number };

const EMPTY_HUD: Hud = { fps: 0, latency: 0, inference: null, resolution: '—', frames: 0 };
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export default function Live({ bottomInset }: { bottomInset: number }) {
  const health = useHealth();
  const camera = useRef<CameraView>(null);
  const [tracker] = useState(() => new Tracker());
  const [permission, requestPermission] = useCameraPermissions();
  const [active, setActive] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [facing, setFacing] = useState<'back' | 'front'>('back');
  const [confidence, setConfidence] = useState(0.35);
  const [confirmTwo, setConfirmTwo] = useState(true);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [frameSize, setFrameSize] = useState({ width: 0, height: 0 });
  const [view, setView] = useState({ width: 0, height: 0 });
  const [status, setStatus] = useState<Status>({ kind: 'idle', title: '', sub: '' });
  const [hud, setHud] = useState<Hud>(EMPTY_HUD);
  const [log, setLog] = useState<LogEntry[]>([]);
  const [unique, setUnique] = useState<Record<string, number>>({});
  const [error, setError] = useState('');
  const [requesting, setRequesting] = useState(false);

  const settings = useRef({ confidence, confirmTwo, ready: health.ready });
  useEffect(() => {
    settings.current = { confidence, confirmTwo, ready: health.ready };
  }, [confidence, confirmTwo, health.ready]);

  function stop() {
    setActive(false);
    setCameraReady(false);
    setTracks([]);
    setStatus({ kind: 'idle', title: '', sub: '' });
    setHud((h) => ({ ...h, fps: 0 }));
  }

  useEffect(() => {
    const subscription = AppState.addEventListener('change', (state) => {
      if (state !== 'active') stop();
    });
    return () => subscription.remove();
  }, []);

  async function start() {
    setError('');
    if (!API_URL) {
      setError('Adresse du serveur CaféVision introuvable.');
      return;
    }
    setRequesting(true);
    try {
      const granted = permission?.granted ? permission : await requestPermission();
      if (!granted.granted) {
        setError('Autorisez la caméra dans les réglages pour lancer le suivi en direct.');
        return;
      }
      tracker.reset();
      setTracks([]);
      setLog([]);
      setUnique({});
      setHud(EMPTY_HUD);
      setStatus({ kind: 'warming', title: 'Ouverture de la caméra', sub: '' });
      if (AppState.currentState !== 'background') setActive(true);
    } catch {
      setError('Impossible d’activer la caméra.');
    } finally {
      setRequesting(false);
    }
  }

  // Capture → detect → track loop, one frame in flight at a time.
  useEffect(() => {
    if (!active || !cameraReady) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | undefined;
    let first = true;
    let frames = 0;
    let fps = 0;
    const session = Date.now().toString(36);
    const begun = performance.now();

    const warmClock = setInterval(() => {
      if (cancelled || frames > 0) return clearInterval(warmClock);
      const seconds = Math.round((performance.now() - begun) / 1000);
      setStatus(
        settings.current.ready
          ? { kind: 'warming', title: 'Analyse en cours', sub: `Première image… ${seconds} s` }
          : { kind: 'warming', title: 'Initialisation du modèle', sub: `Premier lancement, jusqu’à 20 s… ${seconds} s` },
      );
    }, 1000);

    const report = (events: TrackEvent[]) => {
      const observations = events
        .filter((event) => event.type === 'enter')
        .map((event) => ({
          class_name: event.track.class_name,
          confidence: Math.min(1, Math.max(0, event.track.confidence)),
          track: `m${session}-${event.track.id}`,
        }));
      if (observations.length) api('/api/observations', { json: { observations } }).catch(() => {});
    };

    async function step() {
      if (cancelled || !camera.current) return;
      const started = performance.now();
      let photo: File | undefined;
      let timeout: ReturnType<typeof setTimeout> | undefined;
      try {
        const picture = await camera.current.takePictureAsync({ quality: 0.45, shutterSound: false });
        if (!picture) throw new Error('Impossible de lire l’image de la caméra.');
        if (cancelled) return;
        const request = new AbortController();
        controller = request;
        // A cold server loads the model on the first frame: give it time.
        timeout = setTimeout(() => request.abort(), first ? 90000 : 10000);
        const form = new FormData();
        if (Platform.OS !== 'web') {
          photo = new File(picture.uri);
          form.append('photo', photo);
        } else {
          const pixels = await fetch(picture.uri, { signal: request.signal });
          form.append('photo', await pixels.blob(), 'frame.jpg');
        }
        form.append('confidence', String(settings.current.confidence));
        form.append('annotate', 'false');
        const result = await api<DetectResponse>('/api/detect?live=true', { body: form, signal: request.signal });
        if (cancelled) return;
        first = false;
        frames += 1;

        tracker.confirmFrames = settings.current.confirmTwo ? 2 : 1;
        const events = tracker.update(result.detections);
        const visible = tracker.visible().map((track) => ({ ...track }));
        setTracks(visible);
        setFrameSize({ width: result.image_width, height: result.image_height });
        if (visible.length) setStatus({ kind: 'tracking', title: '', sub: '' });
        else if (result.detections.length) setStatus({ kind: 'empty', title: 'Cible repérée', sub: 'Confirmation sur l’image suivante…' });
        else
          setStatus({
            kind: 'empty',
            title: 'Aucun contenant dans le champ',
            sub: `Montrez une tasse, une bouteille ou un verre · seuil ${percent(settings.current.confidence)}`,
          });

        if (events.length) {
          report(events);
          const time = timeFormat.format(new Date());
          setLog((current) =>
            [
              ...events.map((event) => ({
                key: `${frames}-${event.type}-${event.track.key}`,
                type: event.type,
                className: event.track.class_name,
                trackId: event.track.id,
                confidence: event.track.confidence,
                time,
              })),
              ...current,
            ].slice(0, 40),
          );
          if (events.some((event) => event.type === 'enter')) {
            setUnique(Object.fromEntries(tracker.unique));
            tap('light');
          }
        }
        const elapsed = performance.now() - started;
        fps = fps ? fps * 0.8 + (1000 / elapsed) * 0.2 : 1000 / elapsed;
        setHud({
          fps,
          latency: Math.round(elapsed),
          inference: result.inference_ms ? Math.round(result.inference_ms) : null,
          resolution: `${result.image_width}×${result.image_height}`,
          frames,
        });
        setError('');
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          setError(err.message);
          stop();
          return;
        }
        const message = controller?.signal.aborted ? 'Le serveur met trop de temps à répondre…' : errorText(err, 'L’analyse a échoué.');
        clearInterval(warmClock);
        setStatus({ kind: 'error', title: 'Analyse interrompue', sub: `${message} Nouvel essai…` });
        await sleep(1000);
      } finally {
        clearTimeout(timeout);
        controller = undefined;
        try {
          if (photo?.exists) photo.delete();
        } catch {
          // The system may already have cleared the camera cache.
        }
      }
      if (!cancelled) timer = setTimeout(() => void step(), Math.max(0, 120 - (performance.now() - started)));
    }

    void step();
    return () => {
      cancelled = true;
      clearInterval(warmClock);
      clearTimeout(timer);
      controller?.abort();
    };
  }, [active, cameraReady, tracker]);

  // Camera preview fills the 3:4 viewport ("cover"); map image boxes onto it.
  const scale = frameSize.width ? Math.max(view.width / frameSize.width, view.height / frameSize.height) : 0;
  const dx = (view.width - frameSize.width * scale) / 2;
  const dy = (view.height - frameSize.height * scale) / 2;
  const total = Object.values(unique).reduce((sum, value) => sum + value, 0);
  const showStatus = active && status.kind !== 'tracking' && status.kind !== 'idle';

  return (
    <ScrollView contentContainerStyle={[s.content, { paddingBottom: bottomInset + 24 }]}>
      <ScreenHeading eyebrow="Module 03 · Temps réel" title="Live tracking" lede="Chaque contenant suivi, compté une seule fois." />

      <View style={[s.viewport, active && s.viewportLive]} onLayout={(event) => setView(event.nativeEvent.layout)}>
        {active ? (
          <>
            <CameraView
              key={facing}
              ref={camera}
              style={StyleSheet.absoluteFill}
              facing={facing}
              pictureSize="640x480"
              animateShutter={false}
              onCameraReady={() => setCameraReady(true)}
              onMountError={() => {
                setError('Impossible de démarrer la caméra.');
                stop();
              }}
            />
            {scale
              ? tracks.map((track) => {
                  const info = classInfo(track.class_name);
                  return (
                    <DetectionBox
                      key={track.key}
                      rect={placeBox(track.box, scale, dx, dy, facing === 'front' ? frameSize.width : 0)}
                      color={info.color}
                      label={`${info.label.toUpperCase()} #${track.id}`}
                      confidence={track.confidence}
                      stale={track.misses > 0}
                    />
                  );
                })
              : null}
            <Corners color={C.cyan} />
            <View style={s.hudTop}>
              <View style={s.livePill}>
                <Dot state="live" size={6} />
                <Text style={s.livePillText}>LIVE</Text>
                <Text style={s.livePillFps}>{hud.fps.toFixed(1)} i/s</Text>
              </View>
              <View style={s.hudRight}>
                <Text style={s.hudMono}>{hud.resolution}</Text>
                <Text style={s.hudMono}>{hud.latency ? `${hud.latency} ms` : '— ms'}</Text>
              </View>
            </View>
            {showStatus ? (
              <View style={[s.status, status.kind === 'error' && s.statusError]}>
                {status.kind === 'warming' ? <ActivityIndicator size="small" color={C.cyan} /> : null}
                {status.kind === 'error' ? <Icon name="bolt" size={18} color={C.bad} /> : null}
                {status.kind === 'empty' ? <Icon name="scan" size={18} color={C.amber} /> : null}
                <View style={{ flex: 1 }}>
                  <Text style={s.statusTitle}>{status.title}</Text>
                  {status.sub ? <Text style={s.statusSub}>{status.sub}</Text> : null}
                </View>
              </View>
            ) : null}
            {tracks.length ? (
              <View style={s.trackedPill}>
                <Text style={s.trackedText}>
                  {tracks.length} suivi{tracks.length > 1 ? 's' : ''}
                </Text>
              </View>
            ) : null}
          </>
        ) : (
          <View style={s.idle}>
            <View style={s.idleRing}>
              <View style={s.idleCore}>
                <Icon name="live" size={34} color={C.cyan} stroke={1.5} />
              </View>
            </View>
            <Text style={s.idleTitle}>Caméra en veille</Text>
            <Text style={s.idleText}>Pointez le téléphone vers le comptoir. Le modèle suit chaque tasse, bouteille et verre, image après image.</Text>
          </View>
        )}
      </View>

      <View style={s.controls}>
        <Btn
          style={{ flex: 1 }}
          kind={active ? 'live' : 'primary'}
          icon={active ? 'stop' : 'play'}
          label={active ? 'Arrêter le suivi' : 'Démarrer le suivi'}
          busy={requesting}
          onPress={active ? stop : () => void start()}
        />
        <IconBtn
          icon="flip"
          label="Changer de caméra"
          onPress={() => {
            setCameraReady(false);
            setTracks([]);
            tracker.reset();
            setFacing((current) => (current === 'back' ? 'front' : 'back'));
          }}
        />
      </View>

      {error ? <Banner text={error} /> : null}

      <View style={s.metrics}>
        <Metric label="Débit" value={hud.fps ? hud.fps.toFixed(1) : '0.0'} unit="i/s" accent />
        <Metric label="Aller-retour" value={hud.latency ? String(hud.latency) : '—'} unit="ms" />
        <Metric label="Inférence" value={hud.inference ? String(hud.inference) : '—'} unit="ms" />
        <Metric label="Suivis" value={String(tracks.length)} accent />
        <Metric label="Uniques" value={String(total)} />
        <Metric label="Images" value={num(hud.frames)} />
      </View>

      <Panel eyebrow="Réglages" title="Détection">
        <View style={s.settingHead}>
          <Text style={s.settingLabel}>Seuil de confiance</Text>
          <Text style={s.settingValue}>{percent(confidence)}</Text>
        </View>
        <Slider label="Seuil de confiance" value={confidence} min={0.05} max={0.95} step={0.05} onChange={setConfidence} />
        <View style={s.switchRow}>
          <View style={{ flex: 1, gap: 2 }}>
            <Text style={s.settingLabel}>Confirmation sur 2 images</Text>
            <Text style={s.help}>Évite de compter un reflet ou un faux positif d’une seule image.</Text>
          </View>
          <Switch
            value={confirmTwo}
            onValueChange={(value) => {
              tap();
              setConfirmTwo(value);
            }}
            trackColor={{ false: 'rgba(255,236,210,0.12)', true: 'rgba(232,163,61,0.55)' }}
            thumbColor={confirmTwo ? C.amberHi : C.text2}
            ios_backgroundColor="rgba(255,236,210,0.12)"
          />
        </View>
      </Panel>

      <Panel eyebrow="Session" title="Contenants uniques" glow={total ? 'cyan' : undefined}>
        <View style={s.session}>
          {MODEL_CLASSES.map((name) => (
            <View key={name} style={s.sessionItem}>
              <Text style={s.sessionCount}>{num(unique[name] ?? 0)}</Text>
              <View style={s.sessionLabel}>
                <Swatch color={classInfo(name).color} size={8} />
                <Text style={s.sessionLabelText}>{classInfo(name).label}</Text>
              </View>
            </View>
          ))}
          <View style={[s.sessionItem, s.sessionTotal]}>
            <Text style={[s.sessionCount, { color: C.amberHi }]}>{num(total)}</Text>
            <Text style={s.sessionLabelText}>Total</Text>
          </View>
        </View>
        <Micro>Chaque contenant confirmé est transmis (sans image) au rapprochement de caisse.</Micro>
      </Panel>

      <Panel eyebrow="Journal" title="Événements">
        {log.length ? (
          <View>
            {log.map((entry, index) => {
              const info = classInfo(entry.className);
              const e = info.feminine ? 'e' : '';
              return (
                <View key={entry.key} style={[s.event, index > 0 && s.eventBorder]}>
                  <Text style={s.eventTime}>{entry.time}</Text>
                  <Text style={[s.eventIcon, { color: entry.type === 'enter' ? C.cyan : C.text3 }]}>{entry.type === 'enter' ? '▲' : '▼'}</Text>
                  <Swatch color={info.color} size={8} />
                  <Text style={[s.eventText, entry.type === 'exit' && { color: C.text3 }]} numberOfLines={1}>
                    {info.label} #{entry.trackId} {entry.type === 'enter' ? `détecté${e}` : `sorti${e} du champ`}
                  </Text>
                  <Text style={s.eventConf}>{percent(entry.confidence)}</Text>
                </View>
              );
            })}
          </View>
        ) : (
          <EmptyNote text="Les entrées et sorties de champ s’afficheront ici dès le démarrage du suivi." />
        )}
      </Panel>
    </ScrollView>
  );
}

function Metric({ label, value, unit, accent }: { label: string; value: string; unit?: string; accent?: boolean }) {
  return (
    <View style={s.metric}>
      <Micro>{label}</Micro>
      <Text style={[s.metricValue, accent && { color: C.cyan }]}>
        {value}
        {unit && value !== '—' ? <Text style={s.metricUnit}> {unit}</Text> : null}
      </Text>
    </View>
  );
}

const s = StyleSheet.create({
  content: { padding: 16, gap: 14 },
  viewport: {
    aspectRatio: 3 / 4,
    borderRadius: 24,
    overflow: 'hidden',
    backgroundColor: '#050404',
    borderWidth: 1,
    borderColor: C.edgeStrong,
  },
  viewportLive: { borderColor: 'rgba(95,212,230,0.45)' },
  hudTop: { position: 'absolute', left: 14, right: 14, top: 14, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-start' },
  livePill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingRight: 10,
    paddingLeft: 2,
    paddingVertical: 2,
    borderRadius: 999,
    backgroundColor: 'rgba(5,4,4,0.7)',
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.4)',
  },
  livePillText: { color: C.cyan, fontFamily: mono, fontSize: 11, fontWeight: '700', letterSpacing: 1.5 },
  livePillFps: { color: C.text2, fontFamily: mono, fontSize: 11, marginLeft: 4 },
  hudRight: { alignItems: 'flex-end', gap: 2, backgroundColor: 'rgba(5,4,4,0.6)', borderRadius: 8, paddingHorizontal: 8, paddingVertical: 4 },
  hudMono: { color: C.text2, fontFamily: mono, fontSize: 10 },
  status: {
    position: 'absolute',
    left: 16,
    right: 16,
    bottom: 18,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    padding: 12,
    borderRadius: 16,
    backgroundColor: 'rgba(10,9,8,0.82)',
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.3)',
  },
  statusError: { borderColor: 'rgba(255,107,107,0.45)' },
  statusTitle: { color: C.text, fontSize: 14, fontWeight: '700' },
  statusSub: { color: C.text2, fontSize: 12, marginTop: 2 },
  trackedPill: {
    position: 'absolute',
    bottom: 16,
    alignSelf: 'center',
    paddingHorizontal: 12,
    paddingVertical: 5,
    borderRadius: 999,
    backgroundColor: 'rgba(95,212,230,0.16)',
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.5)',
  },
  trackedText: { color: C.cyan, fontFamily: mono, fontSize: 11, fontWeight: '700', letterSpacing: 1 },
  idle: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 28, gap: 10 },
  idleRing: {
    width: 120,
    height: 120,
    borderRadius: 60,
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.25)',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 10,
  },
  idleCore: {
    width: 84,
    height: 84,
    borderRadius: 42,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: C.cyanTint,
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.45)',
  },
  idleTitle: { color: C.text, fontSize: 18, fontWeight: '700' },
  idleText: { color: C.text3, fontSize: 13, lineHeight: 19, textAlign: 'center' },
  controls: { flexDirection: 'row', gap: 10, alignItems: 'center' },
  metrics: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  metric: {
    flexBasis: '31%',
    flexGrow: 1,
    padding: 12,
    gap: 4,
    borderRadius: 14,
    backgroundColor: C.panel,
    borderWidth: 1,
    borderColor: C.edge,
  },
  metricValue: { color: C.text, fontSize: 22, fontWeight: '300', fontVariant: ['tabular-nums'] },
  metricUnit: { color: C.text3, fontSize: 11, fontWeight: '600' },
  settingHead: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  settingLabel: { color: C.text, fontSize: 14, fontWeight: '600' },
  settingValue: { color: C.amberHi, fontFamily: mono, fontSize: 15, fontWeight: '700' },
  switchRow: { flexDirection: 'row', alignItems: 'center', gap: 12, paddingTop: 4 },
  help: { color: C.text3, fontSize: 12, lineHeight: 17 },
  session: { flexDirection: 'row', gap: 8 },
  sessionItem: {
    flex: 1,
    alignItems: 'center',
    gap: 6,
    paddingVertical: 12,
    borderRadius: 14,
    backgroundColor: 'rgba(255,236,210,0.03)',
    borderWidth: 1,
    borderColor: C.edge,
  },
  sessionTotal: { borderColor: 'rgba(232,163,61,0.35)', backgroundColor: C.amberTint },
  sessionCount: { color: C.text, fontSize: 26, fontWeight: '300', fontVariant: ['tabular-nums'] },
  sessionLabel: { flexDirection: 'row', alignItems: 'center', gap: 5 },
  sessionLabelText: { color: C.text2, fontSize: 11, fontWeight: '600' },
  event: { flexDirection: 'row', alignItems: 'center', gap: 8, paddingVertical: 9 },
  eventBorder: { borderTopWidth: StyleSheet.hairlineWidth, borderTopColor: C.edge },
  eventTime: { color: C.text3, fontFamily: mono, fontSize: 11, width: 60 },
  eventIcon: { fontSize: 10, width: 10 },
  eventText: { color: C.text, fontSize: 13, flex: 1 },
  eventConf: { color: C.text2, fontFamily: mono, fontSize: 11 },
});
