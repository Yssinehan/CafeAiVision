import { useState } from 'react';
import { View } from 'react-native';
import Svg, { Defs, Line, LinearGradient, Path, Rect, Stop, Text as SvgText } from 'react-native-svg';

import { C, mono, niceCeil, num } from './theme';

export type Series = { key: string; color: string; values: number[] };
export type Tick = { index: number; text: string; anchor?: 'start' | 'middle' | 'end' };

function roundedBar(x: number, y: number, w: number, h: number) {
  const r = Math.min(4, w / 2, h);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

/**
 * Bar chart drawn with react-native-svg, following the web marks: thin bars with
 * 4 px rounded data ends on the baseline, 2 px gap between paired bars, recessive
 * grid with three ticks, one axis. Tap or scrub to inspect a column.
 */
export function BarChart({
  series,
  height = 200,
  ticks,
  tickText,
  coverage,
  selected,
  onSelect,
  nowLine,
}: {
  series: Series[];
  height?: number;
  ticks?: Tick[];
  tickText?: (index: number) => string;
  coverage?: number[];
  selected: number | null;
  onSelect: (index: number | null) => void;
  nowLine?: boolean;
}) {
  const [width, setWidth] = useState(0);
  const count = series[0]?.values.length ?? 0;
  const pad = { top: 10, right: 6, bottom: coverage ? 32 : 22, left: 30 };
  const plotW = Math.max(1, width - pad.left - pad.right);
  const plotH = height - pad.top - pad.bottom;
  const max = Math.max(0, ...series.flatMap((s) => s.values));
  const niceMax = niceCeil(max || 4);
  const slot = count ? plotW / count : plotW;
  const grouped = series.length > 1;
  const xTicks = ticks ?? (tickText && width ? spacedTicks(count, plotW, tickText) : []);
  const barW = grouped ? Math.max(2, Math.min(12, (slot - 6) / 2)) : Math.max(2, Math.min(18, slot - 2));

  const pick = (x: number) => {
    if (!count) return;
    const index = Math.floor((x - pad.left) / slot);
    onSelect(Math.max(0, Math.min(count - 1, index)));
  };

  return (
    <View
      style={{ height }}
      onLayout={(event) => setWidth(event.nativeEvent.layout.width)}
      onStartShouldSetResponder={() => true}
      onResponderGrant={(event) => {
        const index = Math.floor((event.nativeEvent.locationX - pad.left) / slot);
        if (index === selected) onSelect(null);
        else pick(event.nativeEvent.locationX);
      }}
      onResponderMove={(event) => pick(event.nativeEvent.locationX)}
    >
      {width ? (
        <Svg width={width} height={height} pointerEvents="none">
          <Defs>
            {series.map((s) => (
              <LinearGradient key={s.key} id={`g-${s.key}`} x1="0" y1="0" x2="0" y2="1">
                <Stop offset="0" stopColor={s.color} stopOpacity={1} />
                <Stop offset="1" stopColor={s.color} stopOpacity={0.7} />
              </LinearGradient>
            ))}
          </Defs>
          {[0, niceMax / 2, niceMax].map((tick) => {
            const y = pad.top + plotH - (tick / niceMax) * plotH;
            return [
              <Line
                key={`l${tick}`}
                x1={pad.left}
                x2={width - pad.right}
                y1={y}
                y2={y}
                stroke={tick ? C.grid : C.edgeStrong}
                strokeWidth={1}
              />,
              <SvgText key={`t${tick}`} x={pad.left - 7} y={y + 3.5} fontSize={10} fill={C.text3} textAnchor="end" fontFamily={mono}>
                {num(tick)}
              </SvgText>,
            ];
          })}
          {selected !== null && selected < count ? (
            <Rect x={pad.left + selected * slot} y={pad.top} width={slot} height={plotH} fill="rgba(255,236,210,0.06)" rx={3} />
          ) : null}
          {Array.from({ length: count }, (_, i) => {
            const center = pad.left + i * slot + slot / 2;
            const dim = selected !== null && selected !== i;
            return series.map((s, k) => {
              const value = s.values[i];
              const x = grouped ? (k === 0 ? center - barW - 1 : center + 1) : center - barW / 2;
              if (!value) {
                return grouped ? null : (
                  <Rect key={`${s.key}${i}`} x={x} y={pad.top + plotH - 2} width={barW} height={2} rx={1} fill={C.edgeStrong} opacity={dim ? 0.4 : 1} />
                );
              }
              const h = Math.max(2, (value / niceMax) * plotH);
              return (
                <Path key={`${s.key}${i}`} d={roundedBar(x, pad.top + plotH - h, barW, h)} fill={`url(#g-${s.key})`} opacity={dim ? 0.35 : 1} />
              );
            });
          })}
          {coverage?.map((ratio, i) =>
            ratio > 0 ? (
              <Rect
                key={`c${i}`}
                x={pad.left + i * slot + 1}
                y={pad.top + plotH + 4}
                width={Math.max(1, slot - 2)}
                height={4}
                rx={2}
                fill={C.cyan}
                opacity={ratio >= 0.5 ? 0.85 : 0.35}
              />
            ) : null,
          )}
          {nowLine && count ? (
            <Line
              x1={pad.left + (count - 0.5) * slot}
              x2={pad.left + (count - 0.5) * slot}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke={C.cyan}
              strokeWidth={1}
              strokeDasharray="3 3"
              opacity={0.7}
            />
          ) : null}
          {xTicks.map((tick) => (
            <SvgText
              key={`x${tick.index}`}
              x={pad.left + (tick.index + 0.5) * slot}
              y={height - 5}
              fontSize={10}
              fill={C.text3}
              textAnchor={tick.anchor ?? 'middle'}
              fontFamily={mono}
            >
              {tick.text}
            </SvgText>
          ))}
        </Svg>
      ) : null}
    </View>
  );
}

/** Spaced x labels that fit the given width (≈ one every 56 px). */
function spacedTicks(count: number, plotWidth: number, text: (index: number) => string): Tick[] {
  const every = Math.max(1, Math.ceil(count / Math.max(2, Math.floor(plotWidth / 56))));
  const ticks: Tick[] = [];
  for (let i = 0; i < count; i += every) ticks.push({ index: i, text: text(i) });
  return ticks;
}
