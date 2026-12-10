import * as Haptics from 'expo-haptics';
import { LinearGradient } from 'expo-linear-gradient';
import { type ReactNode, useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Animated,
  Easing,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
  type StyleProp,
  type ViewStyle,
} from 'react-native';
import Svg, { Circle, Defs, Path, Pattern, RadialGradient, Rect, Stop } from 'react-native-svg';

import { C, mono } from './theme';

export function tap(kind: 'select' | 'light' | 'success' | 'warning' = 'select') {
  if (Platform.OS === 'web') return;
  const run =
    kind === 'select'
      ? Haptics.selectionAsync()
      : kind === 'light'
        ? Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light)
        : Haptics.notificationAsync(
            kind === 'success' ? Haptics.NotificationFeedbackType.Success : Haptics.NotificationFeedbackType.Warning,
          );
  run.catch(() => {});
}

/* ——— Atmosphere ——— */

export function Backdrop() {
  return (
    <View pointerEvents="none" style={StyleSheet.absoluteFill}>
      <Svg width="100%" height="100%">
        <Defs>
          <RadialGradient id="amber" cx="8%" cy="-6%" rx="95%" ry="55%" fx="8%" fy="-6%">
            <Stop offset="0" stopColor={C.amber} stopOpacity={0.2} />
            <Stop offset="1" stopColor={C.amber} stopOpacity={0} />
          </RadialGradient>
          <RadialGradient id="cyan" cx="105%" cy="104%" rx="85%" ry="50%" fx="105%" fy="104%">
            <Stop offset="0" stopColor={C.cyan} stopOpacity={0.12} />
            <Stop offset="1" stopColor={C.cyan} stopOpacity={0} />
          </RadialGradient>
          <Pattern id="grid" width={44} height={44} patternUnits="userSpaceOnUse">
            <Path d="M44 0H0V44" fill="none" stroke={C.grid} strokeWidth={1} />
          </Pattern>
        </Defs>
        <Rect width="100%" height="100%" fill={C.bg} />
        <Rect width="100%" height="55%" fill="url(#grid)" opacity={0.55} />
        <Rect width="100%" height="100%" fill="url(#amber)" />
        <Rect width="100%" height="100%" fill="url(#cyan)" />
      </Svg>
      <LinearGradient
        colors={['rgba(10,9,8,0)', C.bg]}
        start={{ x: 0.5, y: 0.25 }}
        end={{ x: 0.5, y: 0.6 }}
        style={StyleSheet.absoluteFill}
      />
    </View>
  );
}

/* ——— Icons (stroke, 24 grid — same family as the web rail) ——— */

const ICONS: Record<string, { d: string[]; fill?: boolean; circles?: [number, number, number][] }> = {
  dashboard: { d: ['M4 4h6v9H4zM14 4h6v4h-6zM14 12h6v8h-6zM4 17h6v3H4z'] },
  photo: { d: ['M4 6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z', 'M20 15.5l-4.5-4.5L6 20'], circles: [[9, 9.5, 1.8]] },
  live: { d: ['M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2'], circles: [[12, 12, 3.2]] },
  receipt: { d: ['M5 21V4.5l2 1.3 2-1.3 2 1.3 2-1.3 2 1.3 2-1.3 2 1.3V21l-2-1.3-2 1.3-2-1.3-2 1.3-2-1.3-2 1.3-2-1.3z', 'M8.5 9.5h7M8.5 13h7M8.5 16.5h4'] },
  play: { d: ['M8 5.5v13l10.5-6.5z'], fill: true },
  stop: { d: ['M8 7h8a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z'], fill: true },
  camera: { d: ['M4 8.5A1.5 1.5 0 0 1 5.5 7H8l1.6-2.2h4.8L16 7h2.5A1.5 1.5 0 0 1 20 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z'], circles: [[12, 12.8, 3.3]] },
  folder: { d: ['M3.5 7.5a2 2 0 0 1 2-2h3.8l2 2h7.2a2 2 0 0 1 2 2v7.5a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z'] },
  flip: { d: ['M4.5 11a7.5 7.5 0 0 1 13.2-4.3M19.5 13a7.5 7.5 0 0 1-13.2 4.3', 'M18 3.5v3.7h-3.7M6 20.5v-3.7h3.7'] },
  refresh: { d: ['M19.5 12a7.5 7.5 0 1 1-2.2-5.3', 'M19.5 4.5v4.2h-4.2'] },
  plus: { d: ['M12 5v14M5 12h14'] },
  close: { d: ['M6.5 6.5l11 11M17.5 6.5l-11 11'] },
  back: { d: ['M14.5 5.5L8 12l6.5 6.5'] },
  search: { d: ['M19.5 19.5l-4.2-4.2'], circles: [[10.8, 10.8, 6]] },
  check: { d: ['M5 12.5l4.5 4.5L19 7.5'] },
  link: { d: ['M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7', 'M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7'] },
  file: { d: ['M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z', 'M14 3v5h5M9 13h6M9 17h6'] },
  bolt: { d: ['M13 3L5.5 13.5h5.5l-1 7.5 7.5-10.5H12z'] },
  share: { d: ['M12 15V3.5M7.5 8L12 3.5 16.5 8', 'M5 13.5V19a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-5.5'] },
  unlink: { d: ['M5 7h14M10 11v6M14 11v6M6.5 7l.8 12.2a1 1 0 0 0 1 .8h7.4a1 1 0 0 0 1-.8L17.5 7M9.5 7V4.5h5V7'] },
  chip: { d: ['M8 4v3M12 4v3M16 4v3M8 17v3M12 17v3M16 17v3M4 8h3M4 12h3M4 16h3M17 8h3M17 12h3M17 16h3', 'M8 7h8a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H8a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z'] },
  scan: { d: ['M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2', 'M4 12h16'] },
  external: { d: ['M14 4h6v6M20 4l-9 9', 'M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4'] },
};

export type IconName = keyof typeof ICONS;

export function Icon({ name, size = 20, color = C.text2, stroke = 1.7 }: { name: IconName; size?: number; color?: string; stroke?: number }) {
  const icon = ICONS[name];
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24">
      {icon.d.map((d) => (
        <Path
          key={d}
          d={d}
          fill={icon.fill ? color : 'none'}
          stroke={icon.fill ? 'none' : color}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
      {icon.circles?.map(([cx, cy, r]) => (
        <Circle key={`${cx}-${cy}`} cx={cx} cy={cy} r={r} fill="none" stroke={color} strokeWidth={stroke} />
      ))}
    </Svg>
  );
}

/** Brand mark: a crema ring seen through a machine eye. */
export function Logo({ size = 34 }: { size?: number }) {
  return (
    <View style={[styles.logo, { width: size, height: size, borderRadius: size * 0.32 }]}>
      <LinearGradient colors={['#2a1d0e', '#120d08']} style={StyleSheet.absoluteFill} />
      <View>
        <Svg width={size * 0.72} height={size * 0.72} viewBox="0 0 24 24">
          <Circle cx={12} cy={12} r={8.2} fill="none" stroke={C.amber} strokeWidth={2} />
          <Path d="M12 3.8a8.2 8.2 0 0 1 8.2 8.2" fill="none" stroke={C.amberHi} strokeWidth={2} strokeLinecap="round" />
          <Circle cx={12} cy={12} r={3.1} fill={C.cyan} />
          <Circle cx={13.1} cy={10.9} r={0.9} fill="#e8fbff" />
        </Svg>
      </View>
    </View>
  );
}

/* ——— Layout ——— */

export function ScreenHeading({ eyebrow, title, lede, right }: { eyebrow: string; title: string; lede?: string; right?: ReactNode }) {
  return (
    <View style={styles.heading}>
      <View style={{ flex: 1, gap: 4 }}>
        <Text style={styles.eyebrow}>{eyebrow}</Text>
        <Text style={styles.title}>{title}</Text>
        {lede ? <Text style={styles.lede}>{lede}</Text> : null}
      </View>
      {right}
    </View>
  );
}

export function Panel({
  title,
  eyebrow,
  right,
  children,
  style,
  glow,
}: {
  title?: string;
  eyebrow?: string;
  right?: ReactNode;
  children: ReactNode;
  style?: StyleProp<ViewStyle>;
  glow?: 'amber' | 'cyan';
}) {
  return (
    <View style={[styles.panel, glow === 'amber' && styles.panelAmber, glow === 'cyan' && styles.panelCyan, style]}>
      <LinearGradient
        pointerEvents="none"
        colors={['rgba(255,236,210,0.045)', 'rgba(255,236,210,0)']}
        style={styles.panelSheen}
      />
      {title || eyebrow || right ? (
        <View style={styles.panelHead}>
          <View style={{ flex: 1, gap: 3 }}>
            {eyebrow ? <Micro>{eyebrow}</Micro> : null}
            {title ? <Text style={styles.panelTitle}>{title}</Text> : null}
          </View>
          {right}
        </View>
      ) : null}
      {children}
    </View>
  );
}

export function Micro({ children, color = C.text3, style }: { children: ReactNode; color?: string; style?: StyleProp<any> }) {
  return <Text style={[styles.micro, { color }, style]}>{children}</Text>;
}

export function Kpi({
  label,
  value,
  unit,
  sub,
  accent = C.amber,
}: {
  label: string;
  value: string;
  unit?: string;
  sub?: string;
  accent?: string;
}) {
  return (
    <View style={styles.kpi}>
      <View style={[styles.kpiAccent, { backgroundColor: accent }]} />
      <Micro>{label}</Micro>
      <View style={styles.kpiValueRow}>
        <Text style={styles.kpiValue} numberOfLines={1} adjustsFontSizeToFit>
          {value}
        </Text>
        {unit && value !== '—' ? <Text style={styles.kpiUnit}>{unit}</Text> : null}
      </View>
      {sub ? (
        <Text style={styles.kpiSub} numberOfLines={2}>
          {sub}
        </Text>
      ) : null}
    </View>
  );
}

export function KpiGrid({ children }: { children: ReactNode }) {
  return <View style={styles.kpiGrid}>{children}</View>;
}

export function Swatch({ color, size = 9 }: { color: string; size?: number }) {
  return <View style={{ width: size, height: size, borderRadius: 3, backgroundColor: color }} />;
}

export function Chip({ color, label, tone }: { color?: string; label: string; tone?: 'amber' | 'cyan' | 'bad' }) {
  return (
    <View
      style={[
        styles.chip,
        tone === 'amber' && { borderColor: 'rgba(232,163,61,0.4)', backgroundColor: C.amberTint },
        tone === 'cyan' && { borderColor: 'rgba(95,212,230,0.35)', backgroundColor: C.cyanTint },
        tone === 'bad' && { borderColor: 'rgba(255,107,107,0.35)', backgroundColor: C.badTint },
      ]}
    >
      {color ? <Swatch color={color} size={8} /> : null}
      <Text
        style={[
          styles.chipText,
          tone === 'amber' && { color: C.amberHi },
          tone === 'cyan' && { color: C.cyan },
          tone === 'bad' && { color: C.bad },
        ]}
      >
        {label}
      </Text>
    </View>
  );
}

export function Btn({
  label,
  onPress,
  kind = 'primary',
  icon,
  disabled,
  busy,
  small,
  style,
}: {
  label: string;
  onPress: () => void;
  kind?: 'primary' | 'ghost' | 'live' | 'danger';
  icon?: IconName;
  disabled?: boolean;
  busy?: boolean;
  small?: boolean;
  style?: StyleProp<ViewStyle>;
}) {
  const inactive = disabled || busy;
  const fg = kind === 'primary' ? C.ink : kind === 'live' ? C.cyan : kind === 'danger' ? C.bad : C.text;
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled: inactive, busy }}
      disabled={inactive}
      onPress={() => {
        tap('light');
        onPress();
      }}
      style={({ pressed }) => [
        styles.btn,
        small && styles.btnSmall,
        kind === 'primary' && styles.btnPrimary,
        kind === 'ghost' && styles.btnGhost,
        kind === 'live' && styles.btnLive,
        kind === 'danger' && styles.btnDanger,
        pressed && { transform: [{ scale: 0.98 }], opacity: 0.92 },
        inactive && { opacity: 0.5 },
        style,
      ]}
    >
      {kind === 'primary' ? (
        <LinearGradient
          colors={[C.amberHi, C.amber, C.amberDeep]}
          start={{ x: 0, y: 0 }}
          end={{ x: 1, y: 1 }}
          style={[StyleSheet.absoluteFill, { borderRadius: small ? 11 : 14 }]}
        />
      ) : null}
      <View style={[styles.btnInner, small && { gap: 6 }]}>
        {busy ? <ActivityIndicator size="small" color={fg} /> : icon ? <Icon name={icon} size={small ? 15 : 18} color={fg} stroke={2} /> : null}
        <Text style={[styles.btnText, small && styles.btnTextSmall, { color: fg }]} numberOfLines={1}>
          {label}
        </Text>
      </View>
    </Pressable>
  );
}

export function IconBtn({
  icon,
  onPress,
  label,
  active,
  disabled,
}: {
  icon: IconName;
  onPress: () => void;
  label: string;
  active?: boolean;
  disabled?: boolean;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label}
      disabled={disabled}
      hitSlop={6}
      onPress={() => {
        tap();
        onPress();
      }}
      style={({ pressed }) => [styles.iconBtn, active && styles.iconBtnActive, pressed && { opacity: 0.75 }, disabled && { opacity: 0.4 }]}
    >
      <Icon name={icon} size={19} color={active ? C.amber : C.text2} stroke={1.9} />
    </Pressable>
  );
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  small,
}: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  small?: boolean;
}) {
  return (
    <View style={styles.segmented} accessibilityRole="tablist">
      {options.map((option) => {
        const on = option.value === value;
        return (
          <Pressable
            key={option.value}
            accessibilityRole="tab"
            accessibilityState={{ selected: on }}
            onPress={() => {
              if (on) return;
              tap();
              onChange(option.value);
            }}
            style={[styles.segment, small && styles.segmentSmall, on && styles.segmentOn]}
          >
            <Text style={[styles.segmentText, small && { fontSize: 12 }, on && styles.segmentTextOn]} numberOfLines={1}>
              {option.label}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

/** Animated horizontal meter — the mobile twin of the web `.class-row`. */
export function Meter({ ratio, color, height = 8 }: { ratio: number; color: string; height?: number }) {
  const [width] = useState(() => new Animated.Value(0));
  useEffect(() => {
    Animated.timing(width, {
      toValue: Math.max(0, Math.min(1, ratio)),
      duration: 700,
      easing: Easing.out(Easing.cubic),
      useNativeDriver: false,
    }).start();
  }, [ratio, width]);
  return (
    <View style={[styles.track, { height, borderRadius: height / 2 }]}>
      <Animated.View
        style={{
          height,
          borderRadius: height / 2,
          backgroundColor: color,
          width: width.interpolate({ inputRange: [0, 1], outputRange: ['0%', '100%'] }),
        }}
      />
    </View>
  );
}

export function BarRow({
  label,
  swatch,
  ratio,
  color,
  value,
  onPress,
  active,
}: {
  label: string;
  swatch?: string;
  ratio: number;
  color: string;
  value: string;
  onPress?: () => void;
  active?: boolean;
}) {
  return (
    <Pressable disabled={!onPress} onPress={onPress} style={[styles.barRow, active && styles.barRowActive]}>
      <View style={styles.barLabel}>
        {swatch ? <Swatch color={swatch} /> : null}
        <Text style={styles.barLabelText} numberOfLines={1}>
          {label}
        </Text>
      </View>
      <View style={{ flex: 1 }}>
        <Meter ratio={ratio} color={color} />
      </View>
      <Text style={styles.barValue}>{value}</Text>
    </Pressable>
  );
}

/** Pulsing state dot (good / warn / bad / idle). */
export function Dot({ state, size = 8 }: { state: 'good' | 'warn' | 'bad' | 'idle' | 'live'; size?: number }) {
  const [pulse] = useState(() => new Animated.Value(0));
  const color = state === 'good' ? C.good : state === 'warn' ? C.warn : state === 'bad' ? C.bad : state === 'live' ? C.cyan : C.text3;
  const animated = state === 'good' || state === 'live' || state === 'warn';
  useEffect(() => {
    if (!animated) return;
    const loop = Animated.loop(
      Animated.timing(pulse, { toValue: 1, duration: 1800, easing: Easing.out(Easing.quad), useNativeDriver: true }),
    );
    loop.start();
    return () => loop.stop();
  }, [animated, pulse]);
  return (
    <View style={{ width: size * 2.4, height: size * 2.4, alignItems: 'center', justifyContent: 'center' }}>
      {animated ? (
        <Animated.View
          style={{
            position: 'absolute',
            width: size * 2.4,
            height: size * 2.4,
            borderRadius: size * 1.2,
            backgroundColor: color,
            opacity: pulse.interpolate({ inputRange: [0, 1], outputRange: [0.45, 0] }),
            transform: [{ scale: pulse.interpolate({ inputRange: [0, 1], outputRange: [0.4, 1] }) }],
          }}
        />
      ) : null}
      <View style={{ width: size, height: size, borderRadius: size / 2, backgroundColor: color }} />
    </View>
  );
}

/** Touch slider (no native module needed). */
export function Slider({
  value,
  min,
  max,
  step,
  onChange,
  label,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  label: string;
}) {
  const [width, setWidth] = useState(0);
  const ratio = (value - min) / (max - min);
  const pick = (x: number) => {
    if (!width) return;
    const raw = min + Math.max(0, Math.min(1, x / width)) * (max - min);
    const next = Math.round(Math.round(raw / step) * step * 100) / 100;
    if (next !== value) {
      tap();
      onChange(Math.max(min, Math.min(max, next)));
    }
  };
  const nudge = (direction: 1 | -1) => onChange(Math.max(min, Math.min(max, Math.round((value + direction * step) * 100) / 100)));
  return (
    <View
      accessible
      accessibilityRole="adjustable"
      accessibilityLabel={label}
      accessibilityValue={{ text: `${Math.round(value * 100)} %` }}
      accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]}
      onAccessibilityAction={(event) => nudge(event.nativeEvent.actionName === 'increment' ? 1 : -1)}
      onLayout={(event) => setWidth(event.nativeEvent.layout.width)}
      onStartShouldSetResponder={() => true}
      onMoveShouldSetResponder={() => true}
      onResponderTerminationRequest={() => false}
      onResponderGrant={(event) => pick(event.nativeEvent.locationX)}
      onResponderMove={(event) => pick(event.nativeEvent.locationX)}
      style={styles.slider}
    >
      <View pointerEvents="none" style={styles.sliderTrack}>
        <LinearGradient
          colors={[C.amberDeep, C.amber, C.amberHi]}
          start={{ x: 0, y: 0 }}
          end={{ x: 1, y: 0 }}
          style={{ width: `${ratio * 100}%`, height: '100%', borderRadius: 3 }}
        />
      </View>
      <View pointerEvents="none" style={[styles.sliderThumb, { left: Math.max(0, ratio * width - 11) }]}>
        <View style={styles.sliderThumbCore} />
      </View>
    </View>
  );
}

export function EmptyNote({ icon, title, text, children }: { icon?: IconName; title?: string; text: string; children?: ReactNode }) {
  return (
    <View style={styles.empty}>
      {icon ? (
        <View style={styles.emptyIcon}>
          <Icon name={icon} size={22} color={C.amber} />
        </View>
      ) : null}
      {title ? <Text style={styles.emptyTitle}>{title}</Text> : null}
      <Text style={styles.emptyText}>{text}</Text>
      {children}
    </View>
  );
}

export function Banner({ text, tone = 'bad' }: { text: string; tone?: 'bad' | 'warn' | 'info' }) {
  const color = tone === 'bad' ? C.bad : tone === 'warn' ? C.warn : C.cyan;
  return (
    <View accessibilityLiveRegion="polite" style={[styles.banner, { borderColor: `${color}55`, backgroundColor: `${color}14` }]}>
      <View style={[styles.bannerBar, { backgroundColor: color }]} />
      <Text style={[styles.bannerText, { color }]}>{text}</Text>
    </View>
  );
}

export function Row({ label, value, mono: isMono, valueColor }: { label: string; value: string; mono?: boolean; valueColor?: string }) {
  return (
    <View style={styles.row}>
      <Text style={styles.rowLabel}>{label}</Text>
      <Text style={[styles.rowValue, isMono && { fontFamily: mono, fontSize: 12 }, valueColor ? { color: valueColor } : null]} numberOfLines={1}>
        {value}
      </Text>
    </View>
  );
}

export const styles = StyleSheet.create({
  logo: {
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: 'rgba(232,163,61,0.35)',
  },
  heading: { flexDirection: 'row', alignItems: 'flex-end', gap: 12, marginBottom: 4, marginTop: 6 },
  eyebrow: { color: C.amber, fontFamily: mono, fontSize: 11, letterSpacing: 1.6, textTransform: 'uppercase' },
  title: { color: C.text, fontSize: 30, fontWeight: '700', letterSpacing: -0.8 },
  lede: { color: C.text2, fontSize: 14, lineHeight: 20, marginTop: 2 },
  panel: {
    backgroundColor: C.panel,
    borderColor: C.edge,
    borderWidth: 1,
    borderRadius: 22,
    padding: 16,
    gap: 14,
    overflow: 'hidden',
  },
  panelAmber: { borderColor: 'rgba(232,163,61,0.28)' },
  panelCyan: { borderColor: 'rgba(95,212,230,0.25)' },
  panelSheen: { position: 'absolute', left: 0, right: 0, top: 0, height: 90 },
  panelHead: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  panelTitle: { color: C.text, fontSize: 16, fontWeight: '700', letterSpacing: -0.2 },
  micro: { fontFamily: mono, fontSize: 10, letterSpacing: 1.4, textTransform: 'uppercase' },
  kpiGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10 },
  kpi: {
    flexBasis: '47%',
    flexGrow: 1,
    backgroundColor: C.panel,
    borderColor: C.edge,
    borderWidth: 1,
    borderRadius: 18,
    padding: 14,
    paddingTop: 16,
    gap: 6,
    overflow: 'hidden',
  },
  kpiAccent: { position: 'absolute', left: 14, top: 0, width: 26, height: 2, borderRadius: 1 },
  kpiValueRow: { flexDirection: 'row', alignItems: 'baseline', gap: 5 },
  kpiValue: { color: C.text, fontSize: 30, fontWeight: '300', letterSpacing: -1, fontVariant: ['tabular-nums'], flexShrink: 1 },
  kpiUnit: { color: C.text2, fontSize: 13, fontWeight: '600' },
  kpiSub: { color: C.text3, fontSize: 12, lineHeight: 16 },
  chip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    borderWidth: 1,
    borderColor: C.edge,
    backgroundColor: C.panelSoft,
    borderRadius: 999,
    paddingHorizontal: 9,
    paddingVertical: 4,
  },
  chipText: { color: C.text2, fontSize: 12, fontWeight: '600' },
  btn: {
    minHeight: 50,
    borderRadius: 14,
    paddingHorizontal: 18,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    overflow: 'hidden',
  },
  btnInner: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8, flexShrink: 1 },
  btnSmall: { minHeight: 36, borderRadius: 11, paddingHorizontal: 12, gap: 6 },
  btnPrimary: {
    shadowColor: C.amber,
    shadowOpacity: 0.45,
    shadowRadius: 14,
    shadowOffset: { width: 0, height: 4 },
    elevation: 6,
  },
  btnGhost: { borderWidth: 1, borderColor: C.edgeStrong, backgroundColor: 'rgba(255,236,210,0.04)' },
  btnLive: { borderWidth: 1, borderColor: 'rgba(95,212,230,0.5)', backgroundColor: C.cyanTint },
  btnDanger: { borderWidth: 1, borderColor: 'rgba(255,107,107,0.35)', backgroundColor: C.badTint },
  btnText: { fontSize: 15, fontWeight: '700', letterSpacing: 0.1 },
  btnTextSmall: { fontSize: 13 },
  iconBtn: {
    width: 44,
    height: 44,
    borderRadius: 13,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: C.edgeStrong,
    backgroundColor: 'rgba(255,236,210,0.04)',
  },
  iconBtnActive: { borderColor: 'rgba(232,163,61,0.55)', backgroundColor: C.amberTint },
  segmented: {
    flexDirection: 'row',
    backgroundColor: 'rgba(0,0,0,0.35)',
    borderColor: C.edge,
    borderWidth: 1,
    borderRadius: 13,
    padding: 3,
    gap: 2,
  },
  segment: { flex: 1, minHeight: 36, alignItems: 'center', justifyContent: 'center', borderRadius: 10, paddingHorizontal: 6 },
  segmentSmall: { minHeight: 30 },
  segmentOn: { backgroundColor: 'rgba(232,163,61,0.16)', borderWidth: 1, borderColor: 'rgba(232,163,61,0.45)' },
  segmentText: { color: C.text3, fontSize: 13, fontWeight: '600' },
  segmentTextOn: { color: C.amberHi },
  track: { backgroundColor: 'rgba(255,236,210,0.06)', overflow: 'hidden' },
  barRow: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingVertical: 5, borderRadius: 8 },
  barRowActive: { backgroundColor: 'rgba(255,236,210,0.04)' },
  barLabel: { width: 108, flexDirection: 'row', alignItems: 'center', gap: 7 },
  barLabelText: { color: C.text2, fontSize: 13, flexShrink: 1 },
  barValue: { color: C.text, fontSize: 13, fontWeight: '600', minWidth: 46, textAlign: 'right', fontVariant: ['tabular-nums'] },
  slider: { height: 40, justifyContent: 'center' },
  sliderTrack: { height: 6, borderRadius: 3, backgroundColor: 'rgba(255,236,210,0.08)', overflow: 'hidden' },
  sliderThumb: {
    position: 'absolute',
    width: 22,
    height: 22,
    borderRadius: 11,
    backgroundColor: C.bg,
    borderWidth: 2,
    borderColor: C.amber,
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: C.amber,
    shadowOpacity: 0.6,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
    elevation: 4,
  },
  sliderThumbCore: { width: 6, height: 6, borderRadius: 3, backgroundColor: C.amberHi },
  empty: { alignItems: 'center', gap: 8, paddingVertical: 18, paddingHorizontal: 10 },
  emptyIcon: {
    width: 46,
    height: 46,
    borderRadius: 15,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: C.amberTint,
    borderWidth: 1,
    borderColor: 'rgba(232,163,61,0.3)',
    marginBottom: 4,
  },
  emptyTitle: { color: C.text, fontSize: 15, fontWeight: '700', textAlign: 'center' },
  emptyText: { color: C.text3, fontSize: 13, lineHeight: 19, textAlign: 'center' },
  banner: { flexDirection: 'row', borderWidth: 1, borderRadius: 12, overflow: 'hidden' },
  bannerBar: { width: 3 },
  bannerText: { flex: 1, fontSize: 13, lineHeight: 19, padding: 10, paddingLeft: 11 },
  row: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 12,
    paddingVertical: 9,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: C.edge,
  },
  rowLabel: { color: C.text3, fontSize: 13 },
  rowValue: { color: C.text, fontSize: 13, fontWeight: '600', flexShrink: 1, textAlign: 'right' },
});
