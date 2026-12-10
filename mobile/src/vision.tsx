import { LinearGradient } from 'expo-linear-gradient';
import { useEffect, useState } from 'react';
import { Animated, Easing, StyleSheet, Text, View } from 'react-native';

import { C, mono } from './theme';

export type Rect = { left: number; top: number; width: number; height: number };

/** Bounding box with its class tag, like the web `.box`. */
export function DetectionBox({
  rect,
  color,
  label,
  confidence,
  dim,
  active,
  stale,
}: {
  rect: Rect;
  color: string;
  label: string;
  confidence: number;
  dim?: boolean;
  active?: boolean;
  stale?: boolean;
}) {
  const inside = rect.top < 20;
  return (
    <View
      pointerEvents="none"
      style={[
        s.box,
        rect,
        { borderColor: color, shadowColor: color },
        active && { borderWidth: 3 },
        dim && { opacity: 0.3 },
        stale && { opacity: 0.55, borderStyle: 'dashed' },
      ]}
    >
      <View style={[s.fill, { backgroundColor: color }]} />
      <View style={[s.tag, { backgroundColor: color }, inside ? s.tagInside : s.tagAbove]}>
        <Text style={s.tagText} numberOfLines={1}>
          {label}
        </Text>
        <Text style={s.tagConf}>{Math.round(confidence * 100)}%</Text>
      </View>
    </View>
  );
}

/** Viewfinder corners. */
export function Corners({ color = C.amber, size = 22, inset = 10 }: { color?: string; size?: number; inset?: number }) {
  const base = { position: 'absolute' as const, width: size, height: size, borderColor: color };
  return (
    <View pointerEvents="none" style={StyleSheet.absoluteFill}>
      <View style={[base, { left: inset, top: inset, borderLeftWidth: 2, borderTopWidth: 2, borderTopLeftRadius: 8 }]} />
      <View style={[base, { right: inset, top: inset, borderRightWidth: 2, borderTopWidth: 2, borderTopRightRadius: 8 }]} />
      <View style={[base, { left: inset, bottom: inset, borderLeftWidth: 2, borderBottomWidth: 2, borderBottomLeftRadius: 8 }]} />
      <View style={[base, { right: inset, bottom: inset, borderRightWidth: 2, borderBottomWidth: 2, borderBottomRightRadius: 8 }]} />
    </View>
  );
}

/** Cyan scanning sweep shown while the model reads an image. */
export function ScanSweep({ height }: { height: number }) {
  const [progress] = useState(() => new Animated.Value(0));
  useEffect(() => {
    const loop = Animated.loop(
      Animated.timing(progress, { toValue: 1, duration: 1600, easing: Easing.inOut(Easing.sin), useNativeDriver: true }),
    );
    loop.start();
    return () => loop.stop();
  }, [progress]);
  return (
    <View pointerEvents="none" style={[StyleSheet.absoluteFill, { overflow: 'hidden' }]}>
      <View style={[StyleSheet.absoluteFill, { backgroundColor: 'rgba(10,9,8,0.35)' }]} />
      <Animated.View
        style={{
          position: 'absolute',
          left: 0,
          right: 0,
          height: 70,
          transform: [{ translateY: progress.interpolate({ inputRange: [0, 1], outputRange: [-70, height] }) }],
        }}
      >
        <LinearGradient colors={['rgba(95,212,230,0)', 'rgba(95,212,230,0.28)']} style={{ flex: 1 }} />
        <View style={{ height: 2, backgroundColor: C.cyan, shadowColor: C.cyan, shadowOpacity: 1, shadowRadius: 8, elevation: 4 }} />
      </Animated.View>
    </View>
  );
}

/** Maps an image-space box to the on-screen rectangle of an image drawn at `scale`, offset by (`dx`, `dy`). */
export function placeBox(
  box: [number, number, number, number],
  scale: number,
  dx: number,
  dy: number,
  mirrorWidth = 0,
): Rect {
  let [x1, , x2] = box;
  const [, y1, , y2] = box;
  if (mirrorWidth) [x1, x2] = [mirrorWidth - x2, mirrorWidth - x1];
  return { left: dx + x1 * scale, top: dy + y1 * scale, width: (x2 - x1) * scale, height: (y2 - y1) * scale };
}

const s = StyleSheet.create({
  box: {
    position: 'absolute',
    borderWidth: 2,
    borderRadius: 6,
    shadowOpacity: 0.8,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 0 },
  },
  fill: { ...StyleSheet.absoluteFill, opacity: 0.08, borderRadius: 4 },
  tag: {
    position: 'absolute',
    left: -2,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 5,
    maxWidth: 190,
  },
  tagAbove: { top: -21 },
  tagInside: { top: 2, left: 2 },
  tagText: { color: C.ink, fontSize: 10, fontWeight: '800', letterSpacing: 0.6, flexShrink: 1 },
  tagConf: { color: C.ink, fontSize: 10, fontFamily: mono, opacity: 0.8 },
});
