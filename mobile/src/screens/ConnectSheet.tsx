import * as DocumentPicker from 'expo-document-picker';
import { File } from 'expo-file-system';
import { LinearGradient } from 'expo-linear-gradient';
import { useState } from 'react';
import {
  KeyboardAvoidingView,
  Linking,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  Share,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { api, API_URL, errorText, type Connection, type Provider } from '../api';
import { C, hueOf, mono, plural, TIME_ZONE } from '../theme';
import { Banner, Btn, Icon, Micro, tap } from '../ui';

const MAX_CSV_BYTES = 5 * 1024 * 1024;
const ROLES: Record<string, string> = {
  datetime: 'date',
  time: 'heure',
  ticket: 'ticket',
  product: 'produit',
  quantity: 'quantité',
  unit_price: 'prix',
  total: 'total',
  status: 'statut',
  currency: 'devise',
};

export function Monogram({ provider, size = 42 }: { provider: Pick<Provider, 'id' | 'name' | 'kind'>; size?: number }) {
  const radius = size * 0.29;
  if (provider.kind === 'webhook' || provider.kind === 'csv') {
    return (
      <View style={[m.generic, { width: size, height: size, borderRadius: radius }]}>
        <Icon name={provider.kind === 'webhook' ? 'link' : 'file'} size={size * 0.48} color={C.cyan} />
      </View>
    );
  }
  const h = hueOf(provider.id);
  const text = (provider.name.replace(/[^A-Za-z0-9]/g, '').slice(0, 2) || '?').toUpperCase();
  return (
    <View style={{ width: size, height: size, borderRadius: radius, overflow: 'hidden', shadowColor: `hsl(${h}, 70%, 50%)`, shadowOpacity: 0.5, shadowRadius: 8, elevation: 3 }}>
      <LinearGradient
        colors={[`hsl(${h}, 72%, 66%)`, `hsl(${h}, 62%, 46%)`]}
        start={{ x: 0, y: 0 }}
        end={{ x: 1, y: 1 }}
        style={{ flex: 1, alignItems: 'center', justifyContent: 'center' }}
      >
        <Text style={{ color: '#1a1206', fontWeight: '700', fontSize: size * 0.36, letterSpacing: -0.4 }}>{text}</Text>
      </LinearGradient>
    </View>
  );
}

type Step = { kind: 'pick' } | { kind: 'form'; provider: Provider } | { kind: 'done'; title: string; text: string; extra?: 'webhook' | 'csv'; url?: string; columns?: string };

/**
 * Bottom sheet to link a register: pick a provider, then API key / webhook / CSV.
 * Keys typed here are only sent to the CaféVision server, which tests and stores them.
 */
export default function ConnectSheet({
  visible,
  providers,
  example,
  initial,
  onClose,
}: {
  visible: boolean;
  providers: Provider[];
  example: unknown;
  initial: { provider?: Provider; csvConnection?: string };
  onClose: () => void;
}) {
  const insets = useSafeAreaInsets();
  const [step, setStep] = useState<Step>(initial.provider ? { kind: 'form', provider: initial.provider } : { kind: 'pick' });
  const [search, setSearch] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [label, setLabel] = useState('');
  const [csv, setCsv] = useState<{ file: Blob; name: string; size: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const csvConnection = initial.csvConnection;

  const openForm = (provider: Provider) => {
    tap();
    setValues({});
    setLabel('');
    setCsv(null);
    setError('');
    setStep({ kind: 'form', provider });
  };

  const back = () => {
    setValues({});
    setError('');
    setStep({ kind: 'pick' });
  };

  const close = () => {
    setValues({}); // Drop any typed key.
    onClose();
  };

  const submitApi = async (provider: Provider) => {
    setBusy(true);
    setError('');
    try {
      const credentials = Object.fromEntries(provider.fields.map((f) => [f.key, (values[f.key] ?? '').trim()]));
      const { connection } = await api<{ connection: Connection }>('/api/pos/connections', {
        json: { provider: provider.id, label: label.trim(), credentials },
      });
      setValues({});
      tap('success');
      setStep({
        kind: 'done',
        title: `Connectée à ${connection.account || provider.name}`,
        text: 'Les ventes des 7 derniers jours sont en cours d’import. Ensuite, la synchronisation se fait automatiquement.',
      });
    } catch (err) {
      tap('warning');
      setError(errorText(err, 'La connexion a échoué.'));
    } finally {
      setBusy(false);
    }
  };

  const submitWebhook = async () => {
    setBusy(true);
    setError('');
    try {
      const { path } = await api<{ path: string }>('/api/pos/webhooks', { json: { label: label.trim() } });
      tap('success');
      setStep({
        kind: 'done',
        title: 'Adresse de réception créée',
        text: 'Configurez votre caisse, ou Zapier / Make, pour envoyer chaque vente en POST JSON à cette adresse. Elle contient un secret : notez-la, elle ne sera plus affichée.',
        extra: 'webhook',
        url: `${API_URL}${path}`,
      });
    } catch (err) {
      setError(errorText(err, 'Impossible de créer l’adresse.'));
    } finally {
      setBusy(false);
    }
  };

  const pickCsv = async () => {
    setError('');
    try {
      const selection = await DocumentPicker.getDocumentAsync({
        type: ['text/csv', 'text/comma-separated-values', 'text/plain', 'application/vnd.ms-excel', 'application/octet-stream'],
        copyToCacheDirectory: true,
      });
      if (selection.canceled) return;
      const [asset] = selection.assets;
      const file = asset.file ?? new File(asset.uri);
      if (file.size > MAX_CSV_BYTES) {
        setError('Ce fichier dépasse la limite de 5 Mo.');
        return;
      }
      setCsv({ file, name: asset.name, size: file.size });
    } catch {
      setError('Impossible d’ouvrir ce fichier.');
    }
  };

  const submitCsv = async () => {
    if (!csv) return;
    setBusy(true);
    setError('');
    try {
      const body = new FormData();
      if (Platform.OS === 'web') body.append('file', csv.file, csv.name);
      else body.append('file', csv.file);
      body.append('tz', TIME_ZONE);
      body.append('label', label.trim());
      if (csvConnection) body.append('connection_id', csvConnection);
      const report = await api<{ imported: number; skipped: number; errors: string[]; columns: Record<string, string> }>('/api/pos/import', { body });
      tap('success');
      setStep({
        kind: 'done',
        title: plural(report.imported, 'ligne importée', 'lignes importées'),
        text: report.skipped
          ? `${plural(report.skipped, 'ligne ignorée', 'lignes ignorées')}. ${report.errors.join(' ')}`
          : 'Toutes les lignes ont été lues.',
        extra: 'csv',
        columns: Object.entries(report.columns)
          .map(([role, header]) => `${ROLES[role] ?? role} ← « ${header} »`)
          .join('\n'),
      });
    } catch (err) {
      setError(errorText(err, 'L’import a échoué.'));
    } finally {
      setBusy(false);
    }
  };

  const term = search.trim().toLowerCase();
  const list = providers.filter((p) => !term || p.kind !== 'api' || p.name.toLowerCase().includes(term));

  return (
    <Modal visible={visible} transparent animationType="slide" onRequestClose={close} statusBarTranslucent>
      <View style={m.scrim}>
        <Pressable style={StyleSheet.absoluteFill} onPress={close} accessibilityLabel="Fermer" />
        <KeyboardAvoidingView behavior={Platform.OS === 'ios' ? 'padding' : undefined} style={m.sheetWrap}>
          <View style={[m.sheet, { paddingBottom: insets.bottom + 16 }]}>
            <View style={m.grabber} />
            <View style={m.head}>
              {step.kind === 'form' && !initial.provider ? (
                <Pressable onPress={back} hitSlop={10} style={m.headBtn} accessibilityRole="button" accessibilityLabel="Retour">
                  <Icon name="back" size={18} color={C.text2} />
                </Pressable>
              ) : null}
              <View style={{ flex: 1 }}>
                <Micro color={C.amber}>Module 04 · Caisse</Micro>
                <Text style={m.headTitle}>{step.kind === 'pick' ? 'Connecter une caisse' : step.kind === 'form' ? step.provider.name : 'C’est fait'}</Text>
              </View>
              <Pressable onPress={close} hitSlop={10} style={m.headBtn} accessibilityRole="button" accessibilityLabel="Fermer">
                <Icon name="close" size={18} color={C.text2} />
              </Pressable>
            </View>

            <ScrollView contentContainerStyle={m.body} keyboardShouldPersistTaps="handled">
              {step.kind === 'pick' ? (
                <>
                  <Text style={m.lede}>
                    Choisissez votre caisse et collez sa clé API. Sinon, deux options universelles fonctionnent avec n’importe quelle caisse.
                  </Text>
                  <View style={m.search}>
                    <Icon name="search" size={17} color={C.text3} />
                    <TextInput
                      value={search}
                      onChangeText={setSearch}
                      placeholder="Rechercher une caisse"
                      placeholderTextColor={C.text3}
                      style={m.searchInput}
                      autoCorrect={false}
                    />
                  </View>
                  <View style={m.grid}>
                    {list.map((p) => (
                      <Pressable key={p.id} onPress={() => openForm(p)} style={({ pressed }) => [m.tile, p.kind !== 'api' && m.tileGeneric, pressed && { opacity: 0.8 }]}>
                        <Monogram provider={p} size={36} />
                        <View style={{ flex: 1 }}>
                          <Text style={m.tileName} numberOfLines={1}>
                            {p.name}
                          </Text>
                          <Text style={m.tileCaption}>{p.kind === 'api' ? 'Clé API' : p.kind === 'webhook' ? 'Universel · URL' : 'Universel · fichier'}</Text>
                        </View>
                      </Pressable>
                    ))}
                  </View>
                </>
              ) : null}

              {step.kind === 'form' ? (
                <>
                  <View style={m.providerHead}>
                    <Monogram provider={step.provider} size={48} />
                    <View style={{ flex: 1, gap: 2 }}>
                      <Text style={m.providerName}>{step.provider.name}</Text>
                      <Text style={m.providerKind}>
                        {step.provider.kind === 'api' ? 'Connexion par clé API' : step.provider.kind === 'webhook' ? 'Réception en direct' : 'Import de fichier'}
                      </Text>
                    </View>
                  </View>
                  <View style={m.help}>
                    <Text style={m.helpText}>
                      <Text style={{ color: C.text, fontWeight: '700' }}>{step.provider.kind === 'api' ? 'Où trouver la clé ? ' : 'Comment ça marche ? '}</Text>
                      {step.provider.key_help}
                    </Text>
                    {step.provider.docs_url ? (
                      <Pressable onPress={() => void Linking.openURL(step.provider.docs_url!)} style={m.docLink} hitSlop={6}>
                        <Text style={m.docLinkText}>Documentation officielle</Text>
                        <Icon name="external" size={13} color={C.cyan} />
                      </Pressable>
                    ) : null}
                  </View>

                  {step.provider.kind === 'api'
                    ? step.provider.fields.map((f) => (
                        <Field key={f.key} label={f.required ? f.label : `${f.label} (facultatif)`} hint={f.help}>
                          <TextInput
                            value={values[f.key] ?? ''}
                            onChangeText={(text) => setValues((current) => ({ ...current, [f.key]: text }))}
                            placeholder={f.placeholder}
                            placeholderTextColor={C.text3}
                            secureTextEntry={f.secret}
                            autoCapitalize="none"
                            autoCorrect={false}
                            autoComplete="off"
                            textContentType={f.secret ? 'password' : 'none'}
                            importantForAutofill="no"
                            style={[m.input, f.secret && { fontFamily: mono }]}
                          />
                        </Field>
                      ))
                    : null}

                  {step.provider.kind === 'csv' ? (
                    <Pressable onPress={() => void pickCsv()} style={({ pressed }) => [m.fileDrop, csv && m.fileDropOn, pressed && { opacity: 0.85 }]}>
                      <Icon name="file" size={26} color={csv ? C.cyan : C.amber} />
                      <Text style={m.fileDropTitle}>{csv ? csv.name : 'Choisir l’export CSV de la caisse'}</Text>
                      <Text style={m.fileDropText}>
                        {csv ? `${Math.max(1, Math.round(csv.size / 1024))} Ko · touchez pour changer` : '5 Mo max · colonnes reconnues automatiquement'}
                      </Text>
                    </Pressable>
                  ) : null}

                  {step.provider.kind !== 'csv' || !csvConnection ? (
                    <Field label="Nom affiché (facultatif)">
                      <TextInput
                        value={label}
                        onChangeText={setLabel}
                        maxLength={80}
                        placeholder={step.provider.kind === 'api' ? `${step.provider.name} — comptoir` : step.provider.kind === 'webhook' ? 'Caisse du comptoir' : 'Export caisse'}
                        placeholderTextColor={C.text3}
                        style={m.input}
                      />
                    </Field>
                  ) : null}

                  {step.provider.kind === 'csv' ? (
                    <Text style={m.foot}>Heures lues dans votre fuseau : {TIME_ZONE}. Réimporter le même fichier ne crée pas de doublons.</Text>
                  ) : null}

                  {error ? <Banner text={error} /> : null}

                  {step.provider.kind === 'api' ? (
                    <Btn
                      label={busy ? 'Vérification de la clé…' : 'Tester et connecter'}
                      icon="check"
                      busy={busy}
                      disabled={step.provider.fields.some((f) => f.required && !(values[f.key] ?? '').trim())}
                      onPress={() => void submitApi(step.provider)}
                    />
                  ) : step.provider.kind === 'webhook' ? (
                    <Btn label="Créer l’adresse de réception" icon="link" busy={busy} onPress={() => void submitWebhook()} />
                  ) : (
                    <Btn label={busy ? 'Import en cours…' : 'Importer les ventes'} icon="file" busy={busy} disabled={!csv} onPress={() => void submitCsv()} />
                  )}
                  <View style={m.secure}>
                    <Icon name="chip" size={14} color={C.text3} />
                    <Text style={m.secureText}>La clé est vérifiée puis conservée sur votre serveur CaféVision uniquement. Rien n’est modifié dans la caisse.</Text>
                  </View>
                </>
              ) : null}

              {step.kind === 'done' ? (
                <View style={{ gap: 14 }}>
                  <View style={m.doneHead}>
                    <View style={m.doneIcon}>
                      <Icon name="check" size={26} color={C.good} stroke={2.2} />
                    </View>
                    <Text style={m.doneTitle}>{step.title}</Text>
                    <Text style={m.doneText}>{step.text}</Text>
                  </View>
                  {step.extra === 'webhook' && step.url ? (
                    <>
                      <Micro>Adresse de réception</Micro>
                      <Text selectable style={m.code}>
                        {step.url}
                      </Text>
                      <Btn kind="ghost" icon="share" label="Partager l’adresse" onPress={() => void Share.share({ message: step.url! })} />
                      <Micro>Format attendu — un ticket, une liste, ou {'{"tickets": [...]}'}</Micro>
                      <Text selectable style={m.code}>
                        {JSON.stringify(example, null, 2)}
                      </Text>
                    </>
                  ) : null}
                  {step.extra === 'csv' && step.columns ? (
                    <>
                      <Micro>Colonnes reconnues</Micro>
                      <Text style={m.code}>{step.columns}</Text>
                    </>
                  ) : null}
                  <Btn label="Terminer" onPress={close} />
                </View>
              ) : null}
            </ScrollView>
          </View>
        </KeyboardAvoidingView>
      </View>
    </Modal>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <View style={{ gap: 6 }}>
      <Micro>{label}</Micro>
      {children}
      {hint ? <Text style={m.hint}>{hint}</Text> : null}
    </View>
  );
}

const m = StyleSheet.create({
  generic: {
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(34,169,190,0.1)',
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.35)',
  },
  scrim: { flex: 1, backgroundColor: 'rgba(0,0,0,0.6)', justifyContent: 'flex-end' },
  sheetWrap: { maxHeight: '92%' },
  sheet: {
    backgroundColor: '#14110e',
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    borderWidth: 1,
    borderColor: C.edgeStrong,
    borderBottomWidth: 0,
  },
  grabber: { alignSelf: 'center', width: 40, height: 4, borderRadius: 2, backgroundColor: C.edgeStrong, marginTop: 10 },
  head: { flexDirection: 'row', alignItems: 'center', gap: 12, paddingHorizontal: 18, paddingTop: 12, paddingBottom: 10 },
  headTitle: { color: C.text, fontSize: 22, fontWeight: '700', letterSpacing: -0.4, marginTop: 2 },
  headBtn: {
    width: 36,
    height: 36,
    borderRadius: 11,
    borderWidth: 1,
    borderColor: C.edgeStrong,
    alignItems: 'center',
    justifyContent: 'center',
  },
  body: { paddingHorizontal: 18, paddingTop: 6, paddingBottom: 8, gap: 14 },
  lede: { color: C.text2, fontSize: 14, lineHeight: 20 },
  search: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    borderRadius: 13,
    borderWidth: 1,
    borderColor: C.edgeStrong,
    backgroundColor: 'rgba(0,0,0,0.3)',
  },
  searchInput: { flex: 1, color: C.text, fontSize: 15, paddingVertical: 11 },
  grid: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  tile: {
    flexBasis: '48%',
    flexGrow: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    padding: 10,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: C.edge,
    backgroundColor: 'rgba(255,236,210,0.03)',
  },
  tileGeneric: { borderColor: 'rgba(95,212,230,0.25)', backgroundColor: 'rgba(34,169,190,0.05)' },
  tileName: { color: C.text, fontSize: 14, fontWeight: '600' },
  tileCaption: { color: C.text3, fontSize: 11, marginTop: 1 },
  providerHead: { flexDirection: 'row', alignItems: 'center', gap: 14 },
  providerName: { color: C.text, fontSize: 18, fontWeight: '700' },
  providerKind: { color: C.text3, fontSize: 13 },
  help: {
    padding: 12,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: 'rgba(95,212,230,0.2)',
    backgroundColor: 'rgba(34,169,190,0.06)',
    gap: 8,
  },
  helpText: { color: C.text2, fontSize: 13, lineHeight: 19 },
  docLink: { flexDirection: 'row', alignItems: 'center', gap: 5, alignSelf: 'flex-start' },
  docLinkText: { color: C.cyan, fontSize: 13, fontWeight: '600' },
  input: {
    color: C.text,
    fontSize: 15,
    paddingHorizontal: 13,
    paddingVertical: 12,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: C.edgeStrong,
    backgroundColor: 'rgba(0,0,0,0.35)',
  },
  hint: { color: C.text3, fontSize: 12, lineHeight: 16 },
  fileDrop: {
    alignItems: 'center',
    gap: 6,
    paddingVertical: 22,
    paddingHorizontal: 14,
    borderRadius: 16,
    borderWidth: 1.5,
    borderStyle: 'dashed',
    borderColor: 'rgba(232,163,61,0.4)',
    backgroundColor: 'rgba(232,163,61,0.04)',
  },
  fileDropOn: { borderColor: 'rgba(95,212,230,0.5)', backgroundColor: 'rgba(34,169,190,0.06)' },
  fileDropTitle: { color: C.text, fontSize: 14, fontWeight: '700', textAlign: 'center' },
  fileDropText: { color: C.text3, fontSize: 12, textAlign: 'center' },
  foot: { color: C.text3, fontSize: 12, lineHeight: 17 },
  secure: { flexDirection: 'row', gap: 8, alignItems: 'flex-start' },
  secureText: { flex: 1, color: C.text3, fontSize: 11.5, lineHeight: 16 },
  doneHead: { alignItems: 'center', gap: 8, paddingVertical: 6 },
  doneIcon: {
    width: 58,
    height: 58,
    borderRadius: 29,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(63,207,142,0.12)',
    borderWidth: 1,
    borderColor: 'rgba(63,207,142,0.4)',
  },
  doneTitle: { color: C.text, fontSize: 18, fontWeight: '700', textAlign: 'center' },
  doneText: { color: C.text2, fontSize: 13, lineHeight: 19, textAlign: 'center' },
  code: {
    color: C.amberHi,
    fontFamily: mono,
    fontSize: 11.5,
    lineHeight: 17,
    padding: 12,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: C.edge,
    backgroundColor: 'rgba(0,0,0,0.4)',
  },
});
