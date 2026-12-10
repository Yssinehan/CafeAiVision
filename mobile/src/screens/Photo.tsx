import * as DocumentPicker from 'expo-document-picker';
import { File, Paths } from 'expo-file-system';
import * as ImagePicker from 'expo-image-picker';
import { useEffect, useRef, useState } from 'react';
import { Image, Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';

import { api, errorText, type DetectResponse } from '../api';
import { Banner, Btn, Chip, EmptyNote, Icon, type IconName, Meter, Micro, Panel, ScreenHeading, Slider, Swatch, tap } from '../ui';
import { C, classInfo, mono, MODEL_CLASSES, percent } from '../theme';
import { Corners, DetectionBox, placeBox, ScanSweep } from '../vision';

type Picked = {
  file: Blob;
  uri: string;
  name: string;
  meta: string;
  previewable: boolean;
  width?: number;
  height?: number;
};

type Result = DetectResponse & { roundTrip: number };

const MAX_BYTES = 15 * 1024 * 1024;
const PREVIEW_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/heic', 'image/heif']);
const MAX_STAGE_HEIGHT = 440;

function release(uri: string | undefined) {
  if (!uri) return;
  if (uri.startsWith('blob:')) {
    URL.revokeObjectURL(uri);
  } else if (Platform.OS !== 'web' && uri.startsWith(Paths.cache.uri)) {
    try {
      const file = new File(uri);
      if (file.exists) file.delete();
    } catch {
      // The system can clear its cache first.
    }
  }
}

export default function Photo({ bottomInset }: { bottomInset: number }) {
  const [picked, setPicked] = useState<Picked | null>(null);
  const pickedUri = useRef<string | undefined>(undefined);
  const [confidence, setConfidence] = useState(0.25);
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [picking, setPicking] = useState(false);
  const [error, setError] = useState('');
  const [focus, setFocus] = useState<number | null>(null);
  const [stageWidth, setStageWidth] = useState(0);

  useEffect(() => () => release(pickedUri.current), []);

  const choose = async (source: 'camera' | 'photos' | 'files') => {
    setError('');
    setPicking(true);
    let selectedUri: string | undefined;
    try {
      let selection: ImagePicker.ImagePickerResult | DocumentPicker.DocumentPickerResult;
      if (source === 'camera') {
        const permission = await ImagePicker.requestCameraPermissionsAsync();
        if (!permission.granted) {
          setError('Autorisez la caméra dans les réglages pour prendre une photo.');
          return;
        }
        selection = await ImagePicker.launchCameraAsync({ mediaTypes: ['images'], quality: 0.9 });
      } else if (source === 'photos') {
        selection = await ImagePicker.launchImageLibraryAsync({
          mediaTypes: ['images'],
          quality: 1,
          preferredAssetRepresentationMode: ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Current,
        });
      } else {
        selection = await DocumentPicker.getDocumentAsync({
          type: ['image/*', 'application/octet-stream'],
          copyToCacheDirectory: true,
          base64: false,
        });
      }
      if (selection.canceled) return;
      const [asset] = selection.assets;
      selectedUri = asset.uri;
      const file = asset.file ?? new File(asset.uri);
      if (file.size > MAX_BYTES) {
        setError('Cette image dépasse la limite de 15 Mo.');
        return;
      }
      const name = ('name' in asset ? asset.name : asset.fileName) ?? (source === 'camera' ? 'Photo du comptoir' : 'Image importée');
      const mime = asset.mimeType ?? (source === 'camera' ? 'image/jpeg' : '');
      const width = 'width' in asset ? asset.width : undefined;
      const height = 'height' in asset ? asset.height : undefined;
      const size = `${(file.size / 1024 / 1024).toFixed(2).replace('.', ',')} Mo`;
      const kind = (mime || 'format inconnu').replace('image/', '').toUpperCase();
      if (pickedUri.current !== asset.uri) release(pickedUri.current);
      pickedUri.current = asset.uri;
      setPicked({
        file,
        uri: asset.uri,
        name,
        meta: [kind, size, width && height ? `${width} × ${height} px` : ''].filter(Boolean).join(' · '),
        previewable: PREVIEW_TYPES.has(mime),
        width,
        height,
      });
      setResult(null);
      setFocus(null);
      tap('light');
    } catch {
      setError('Impossible d’ouvrir cette image. Réessayez.');
    } finally {
      if (selectedUri !== pickedUri.current) release(selectedUri);
      setPicking(false);
    }
  };

  const analyze = async () => {
    if (!picked) return;
    setBusy(true);
    setError('');
    setResult(null);
    setFocus(null);
    const started = performance.now();
    try {
      const form = new FormData();
      form.append('photo', picked.file);
      form.append('confidence', String(confidence));
      form.append('annotate', picked.previewable ? 'false' : 'true');
      const response = await api<DetectResponse>('/api/detect', { body: form });
      response.detections.sort((a, b) => b.confidence - a.confidence);
      setResult({ ...response, roundTrip: performance.now() - started });
      tap(response.detections.length ? 'success' : 'warning');
    } catch (err) {
      setError(errorText(err, 'L’analyse de l’image a échoué.'));
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    release(pickedUri.current);
    pickedUri.current = undefined;
    setPicked(null);
    setResult(null);
    setFocus(null);
    setError('');
  };

  const naturalW = result?.image_width ?? picked?.width;
  const naturalH = result?.image_height ?? picked?.height;
  const aspect = naturalW && naturalH ? naturalW / naturalH : 4 / 3;
  let frameW = stageWidth;
  let frameH = stageWidth / aspect;
  if (frameH > MAX_STAGE_HEIGHT) {
    frameH = MAX_STAGE_HEIGHT;
    frameW = frameH * aspect;
  }
  const scale = result ? frameW / result.image_width : 0;
  const shownUri = picked?.previewable
    ? picked.uri
    : result?.annotated_image
      ? `data:image/jpeg;base64,${result.annotated_image}`
      : null;
  const count = result?.detections.length ?? 0;

  return (
    <ScrollView contentContainerStyle={[s.content, { paddingBottom: bottomInset + 24 }]}>
      <ScreenHeading eyebrow="Module 02 · Analyse" title="Analyse photo" lede="Une image, chaque contenant repéré et qualifié." />

      <Panel style={{ padding: 0, gap: 0 }} glow={busy ? 'cyan' : picked ? 'amber' : undefined}>
        <View style={s.stage} onLayout={(event) => setStageWidth(event.nativeEvent.layout.width - 24)}>
          {picked ? (
            <View style={[s.frame, { width: frameW, height: frameH }]}>
              {shownUri ? (
                <Image source={{ uri: shownUri }} style={StyleSheet.absoluteFill} resizeMode="cover" />
              ) : (
                <View style={s.noPreview}>
                  <Icon name="file" size={30} color={C.text3} />
                  <Text style={s.noPreviewText}>Aperçu indisponible pour ce format.{'\n'}Le résultat annoté s’affichera ici.</Text>
                </View>
              )}
              {result && picked.previewable
                ? result.detections.map((d, i) => {
                    const info = classInfo(d.class_name);
                    return (
                      <DetectionBox
                        key={`${d.class_name}-${i}`}
                        rect={placeBox(d.box, scale, 0, 0)}
                        color={info.color}
                        label={info.label.toUpperCase()}
                        confidence={d.confidence}
                        active={focus === i}
                        dim={focus !== null && focus !== i}
                      />
                    );
                  })
                : null}
              {busy ? <ScanSweep height={frameH} /> : null}
              <Corners color={busy ? C.cyan : C.amber} />
            </View>
          ) : (
            <View style={s.dropzone}>
              <View style={s.dropIcon}>
                <Icon name="scan" size={30} color={C.amber} stroke={1.5} />
              </View>
              <Text style={s.dropTitle}>Montrez le comptoir au modèle</Text>
              <Text style={s.dropText}>Photographiez ou importez une image : tasses, bouteilles et verres sont détectés en quelques centaines de millisecondes.</Text>
              <View style={s.sources}>
                <Source icon="camera" label="Photographier" onPress={() => void choose('camera')} disabled={picking} primary />
                <Source icon="photo" label="Galerie" onPress={() => void choose('photos')} disabled={picking} />
                <Source icon="folder" label="Fichiers" onPress={() => void choose('files')} disabled={picking} />
              </View>
            </View>
          )}
        </View>

        {picked ? (
          <View style={s.fileBar}>
            <View style={{ flex: 1, gap: 2 }}>
              <Text style={s.fileName} numberOfLines={1}>
                {picked.name}
              </Text>
              <Text style={s.fileMeta} numberOfLines={1}>
                {picked.meta}
              </Text>
            </View>
            <Pressable accessibilityRole="button" accessibilityLabel="Changer d’image" onPress={reset} disabled={busy} hitSlop={8} style={s.fileClose}>
              <Icon name="close" size={18} color={C.text2} />
            </Pressable>
          </View>
        ) : null}
      </Panel>

      <Panel eyebrow="Réglage" title="Seuil de confiance" right={<Text style={s.threshold}>{percent(confidence)}</Text>}>
        <Slider label="Seuil de confiance" value={confidence} min={0.05} max={0.95} step={0.05} onChange={setConfidence} />
        <Text style={s.help}>Plus bas : davantage d’objets repérés, mais plus de fausses alertes.</Text>
        <Btn
          label={busy ? 'Analyse en cours…' : result ? 'Relancer l’analyse' : 'Analyser l’image'}
          icon="bolt"
          busy={busy}
          disabled={!picked}
          onPress={() => void analyze()}
        />
      </Panel>

      {error ? <Banner text={error} /> : null}

      {result ? (
        <Panel eyebrow="Résultat" glow="cyan">
          <View style={s.resultHead}>
            <Text style={s.count}>{count}</Text>
            <View style={{ flex: 1, gap: 4 }}>
              <Text style={s.countLabel}>{count > 1 ? 'contenants détectés' : 'contenant détecté'}</Text>
              <Text style={s.latency}>
                inférence {Math.round(result.inference_ms ?? result.roundTrip)} ms · total {Math.round(result.roundTrip)} ms
              </Text>
            </View>
          </View>
          {count ? (
            <View style={{ gap: 6 }}>
              {result.detections.map((d, i) => {
                const info = classInfo(d.class_name);
                const on = focus === i;
                return (
                  <Pressable
                    key={`${d.class_name}-${i}`}
                    onPress={() => {
                      tap();
                      setFocus(on ? null : i);
                    }}
                    style={[s.detection, on && s.detectionOn]}
                  >
                    <Swatch color={info.color} size={10} />
                    <Text style={s.detectionName}>
                      {info.label} <Text style={s.detectionIndex}>#{i + 1}</Text>
                    </Text>
                    <View style={{ width: 90 }}>
                      <Meter ratio={d.confidence} color={info.color} height={5} />
                    </View>
                    <Text style={s.detectionConf}>{percent(d.confidence)}</Text>
                  </Pressable>
                );
              })}
              <Micro style={{ marginTop: 4 }}>Touchez une ligne pour isoler sa boîte</Micro>
            </View>
          ) : (
            <EmptyNote text="Aucun contenant au-dessus du seuil choisi. Essayez un seuil plus bas." />
          )}
          <View style={s.legend}>
            {MODEL_CLASSES.map((name) => (
              <Chip key={name} color={classInfo(name).color} label={classInfo(name).label} />
            ))}
          </View>
        </Panel>
      ) : null}

      <Text style={s.footer}>L’image est analysée en mémoire sur le serveur CaféVision, jamais enregistrée.</Text>
    </ScrollView>
  );
}

function Source({ icon, label, onPress, disabled, primary }: { icon: IconName; label: string; onPress: () => void; disabled?: boolean; primary?: boolean }) {
  return (
    <Pressable
      accessibilityRole="button"
      disabled={disabled}
      onPress={() => {
        tap('light');
        onPress();
      }}
      style={({ pressed }) => [s.source, primary && s.sourcePrimary, pressed && { opacity: 0.8 }, disabled && { opacity: 0.5 }]}
    >
      <Icon name={icon} size={22} color={primary ? C.amber : C.text2} />
      <Text style={[s.sourceText, primary && { color: C.amberHi }]}>{label}</Text>
    </Pressable>
  );
}

const s = StyleSheet.create({
  content: { padding: 16, gap: 14 },
  stage: { padding: 12, alignItems: 'center' },
  frame: { borderRadius: 14, overflow: 'hidden', backgroundColor: '#050404' },
  noPreview: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 10, padding: 20 },
  noPreviewText: { color: C.text3, fontSize: 13, textAlign: 'center', lineHeight: 19 },
  dropzone: {
    alignSelf: 'stretch',
    borderWidth: 1.5,
    borderStyle: 'dashed',
    borderColor: 'rgba(232,163,61,0.35)',
    borderRadius: 16,
    paddingVertical: 28,
    paddingHorizontal: 18,
    alignItems: 'center',
    gap: 8,
    backgroundColor: 'rgba(232,163,61,0.03)',
  },
  dropIcon: {
    width: 62,
    height: 62,
    borderRadius: 20,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: C.amberTint,
    borderWidth: 1,
    borderColor: 'rgba(232,163,61,0.3)',
    marginBottom: 6,
  },
  dropTitle: { color: C.text, fontSize: 17, fontWeight: '700', textAlign: 'center' },
  dropText: { color: C.text3, fontSize: 13, lineHeight: 19, textAlign: 'center', marginBottom: 8 },
  sources: { flexDirection: 'row', gap: 8, alignSelf: 'stretch' },
  source: {
    flex: 1,
    alignItems: 'center',
    gap: 6,
    paddingVertical: 14,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: C.edgeStrong,
    backgroundColor: 'rgba(255,236,210,0.03)',
  },
  sourcePrimary: { borderColor: 'rgba(232,163,61,0.5)', backgroundColor: C.amberTint },
  sourceText: { color: C.text2, fontSize: 12, fontWeight: '700' },
  fileBar: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    paddingHorizontal: 16,
    paddingVertical: 12,
    borderTopWidth: 1,
    borderTopColor: C.edge,
  },
  fileName: { color: C.text, fontSize: 14, fontWeight: '600' },
  fileMeta: { color: C.text3, fontFamily: mono, fontSize: 11 },
  fileClose: {
    width: 34,
    height: 34,
    borderRadius: 10,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: C.edgeStrong,
  },
  threshold: { color: C.amberHi, fontFamily: mono, fontSize: 15, fontWeight: '700' },
  help: { color: C.text3, fontSize: 12, lineHeight: 17, marginTop: -6 },
  resultHead: { flexDirection: 'row', alignItems: 'center', gap: 14 },
  count: { color: C.text, fontSize: 56, fontWeight: '200', letterSpacing: -2, fontVariant: ['tabular-nums'] },
  countLabel: { color: C.text, fontSize: 16, fontWeight: '600' },
  latency: { color: C.cyan, fontFamily: mono, fontSize: 11 },
  detection: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    paddingVertical: 10,
    paddingHorizontal: 10,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: C.edge,
    backgroundColor: 'rgba(255,236,210,0.02)',
  },
  detectionOn: { borderColor: 'rgba(232,163,61,0.5)', backgroundColor: C.amberTint },
  detectionName: { color: C.text, fontSize: 14, fontWeight: '600', flex: 1 },
  detectionIndex: { color: C.text3, fontFamily: mono, fontSize: 11, fontWeight: '400' },
  detectionConf: { color: C.text, fontFamily: mono, fontSize: 12, width: 42, textAlign: 'right' },
  legend: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  footer: { color: C.text3, fontSize: 11, lineHeight: 16, textAlign: 'center', paddingHorizontal: 10 },
});
