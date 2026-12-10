import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { Animated, Easing, Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';

import { HealthContext, useHealthMonitor, type HealthState } from './src/hooks';
import Dashboard from './src/screens/Dashboard';
import Live from './src/screens/Live';
import Photo from './src/screens/Photo';
import Pos from './src/screens/Pos';
import { C, mono } from './src/theme';
import { Backdrop, Dot, Icon, type IconName, Logo, tap } from './src/ui';

type Tab = 'dashboard' | 'photo' | 'live' | 'pos';

const TABS: { id: Tab; label: string; icon: IconName; index: string }[] = [
  { id: 'dashboard', label: 'Supervision', icon: 'dashboard', index: '01' },
  { id: 'photo', label: 'Photo', icon: 'photo', index: '02' },
  { id: 'live', label: 'Live', icon: 'live', index: '03' },
  { id: 'pos', label: 'Caisse', icon: 'receipt', index: '04' },
];

const TAB_BAR_HEIGHT = 66;

export default function App() {
  return (
    <SafeAreaProvider>
      <Shell />
    </SafeAreaProvider>
  );
}

function Shell() {
  const insets = useSafeAreaInsets();
  const health = useHealthMonitor();
  const [tab, setTab] = useState<Tab>('dashboard');
  const [fade] = useState(() => new Animated.Value(1));
  const bottomInset = TAB_BAR_HEIGHT + insets.bottom;

  useEffect(() => {
    fade.setValue(0);
    Animated.timing(fade, { toValue: 1, duration: 260, easing: Easing.out(Easing.cubic), useNativeDriver: true }).start();
  }, [tab, fade]);

  return (
    <HealthContext.Provider value={health}>
      <View style={styles.root}>
        <StatusBar style="light" />
        <Backdrop />
        <Header top={insets.top} health={health} />
        {health.state === 'locked' ? (
          <View style={styles.locked}>
            <Icon name="chip" size={16} color={C.warn} />
            <Text style={styles.lockedText}>Clé d’accès refusée par le serveur. Vérifiez la clé configurée dans mobile/.env.local.</Text>
          </View>
        ) : null}
        <Animated.View
          style={{
            flex: 1,
            opacity: fade,
            transform: [{ translateY: fade.interpolate({ inputRange: [0, 1], outputRange: [8, 0] }) }],
          }}
        >
          {/* Only the active module is mounted: leaving Live stops the camera. */}
          {tab === 'dashboard' ? <Dashboard bottomInset={bottomInset} /> : null}
          {tab === 'photo' ? <Photo bottomInset={bottomInset} /> : null}
          {tab === 'live' ? <Live bottomInset={bottomInset} /> : null}
          {tab === 'pos' ? <Pos bottomInset={bottomInset} /> : null}
        </Animated.View>
        <TabBar
          tab={tab}
          bottom={insets.bottom}
          onChange={(next) => {
            if (next === tab) return;
            tap();
            setTab(next);
          }}
        />
      </View>
    </HealthContext.Provider>
  );
}

function Header({ top, health }: { top: number; health: HealthState }) {
  const state =
    health.state === 'checking' ? 'idle' : health.state === 'offline' ? 'bad' : health.state === 'locked' || !health.model || !health.ready ? 'warn' : 'good';
  const text =
    health.state === 'checking'
      ? 'Connexion…'
      : health.state === 'offline'
        ? 'Serveur injoignable'
        : health.state === 'locked'
          ? 'Accès verrouillé'
          : !health.model
            ? 'Modèle introuvable'
            : health.ready
              ? 'Opérationnel'
              : 'Préchauffage…';
  return (
    <View style={[styles.header, { paddingTop: top + 8 }]}>
      <Logo />
      <View style={{ flex: 1 }}>
        <Text style={styles.brand}>
          Café<Text style={{ color: C.amber }}>Vision</Text>
        </Text>
        <Clock />
      </View>
      <View style={[styles.pill, state === 'bad' && styles.pillBad, state === 'warn' && styles.pillWarn]}>
        <Dot state={state} size={6} />
        <Text style={[styles.pillText, state === 'bad' && { color: C.bad }, state === 'warn' && { color: C.warn }]} numberOfLines={1}>
          {text}
        </Text>
      </View>
    </View>
  );
}

const clockFormat = new Intl.DateTimeFormat('fr-FR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);
  return <Text style={styles.clock}>VISION CORE · {clockFormat.format(now)}</Text>;
}

function TabBar({ tab, bottom, onChange }: { tab: Tab; bottom: number; onChange: (tab: Tab) => void }) {
  return (
    <View style={[styles.tabBar, { height: TAB_BAR_HEIGHT + bottom, paddingBottom: bottom }]}>
      {TABS.map((item) => {
        const on = item.id === tab;
        return (
          <Pressable
            key={item.id}
            accessibilityRole="tab"
            accessibilityState={{ selected: on }}
            accessibilityLabel={item.label}
            onPress={() => onChange(item.id)}
            style={styles.tab}
          >
            <View style={[styles.tabGlow, on && styles.tabGlowOn]} />
            <View style={[styles.tabIcon, on && styles.tabIconOn]}>
              <Icon name={item.icon} size={21} color={on ? C.amber : C.text3} stroke={on ? 1.9 : 1.6} />
            </View>
            <Text style={[styles.tabLabel, on && styles.tabLabelOn]}>
              <Text style={styles.tabIndex}>{item.index} </Text>
              {item.label}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: C.bg },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 11,
    paddingHorizontal: 16,
    paddingBottom: 10,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: C.edge,
    backgroundColor: 'rgba(10,9,8,0.55)',
  },
  brand: { color: C.text, fontSize: 18, fontWeight: '700', letterSpacing: -0.3 },
  clock: { color: C.text3, fontFamily: mono, fontSize: 10, letterSpacing: 1.2, marginTop: 1 },
  pill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingLeft: 3,
    paddingRight: 11,
    paddingVertical: 3,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: 'rgba(63,207,142,0.35)',
    backgroundColor: 'rgba(63,207,142,0.08)',
    maxWidth: 170,
  },
  pillWarn: { borderColor: 'rgba(242,179,61,0.35)', backgroundColor: 'rgba(242,179,61,0.08)' },
  pillBad: { borderColor: 'rgba(255,107,107,0.35)', backgroundColor: 'rgba(255,107,107,0.08)' },
  pillText: { color: C.good, fontSize: 12, fontWeight: '700' },
  locked: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginHorizontal: 16,
    marginTop: 10,
    padding: 10,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: 'rgba(242,179,61,0.35)',
    backgroundColor: 'rgba(242,179,61,0.08)',
  },
  lockedText: { flex: 1, color: C.warn, fontSize: 12, lineHeight: 17 },
  tabBar: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    flexDirection: 'row',
    backgroundColor: 'rgba(12,10,9,0.96)',
    borderTopWidth: 1,
    borderTopColor: C.edge,
  },
  tab: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 4 },
  tabGlow: { position: 'absolute', top: -1, width: 28, height: 2, borderRadius: 1 },
  tabGlowOn: {
    backgroundColor: C.amber,
    shadowColor: C.amber,
    shadowOpacity: 1,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
    elevation: 4,
  },
  tabIcon: { width: 44, height: 30, borderRadius: 10, alignItems: 'center', justifyContent: 'center' },
  tabIconOn: { backgroundColor: C.amberTint },
  tabLabel: { color: C.text3, fontSize: 11, fontWeight: '600' },
  tabLabelOn: { color: C.amberHi },
  tabIndex: { fontFamily: mono, fontSize: 9, color: C.text3 },
});
