import type { Detection } from './api';

/** Port of the web IoU tracker: a container gets an id once seen on `confirmFrames` frames. */

export type Track = {
  key: number;
  id: number;
  class_name: string;
  box: Detection['box'];
  confidence: number;
  hits: number;
  misses: number;
};

export type TrackEvent = { type: 'enter' | 'exit'; track: Track };

function iou(a: Detection['box'], b: Detection['box']) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

export class Tracker {
  confirmFrames: number;
  maxMisses: number;
  minIou: number;
  tracks: Track[] = [];
  nextId = 1;
  nextKey = 1;
  unique = new Map<string, number>();

  constructor({ confirmFrames = 2, maxMisses = 2, minIou = 0.3 } = {}) {
    this.confirmFrames = confirmFrames;
    this.maxMisses = maxMisses;
    this.minIou = minIou;
  }

  reset() {
    this.tracks = [];
    this.nextId = 1;
    this.nextKey = 1;
    this.unique = new Map();
  }

  update(detections: Detection[]): TrackEvent[] {
    const events: TrackEvent[] = [];
    const pairs: { t: number; d: number; overlap: number }[] = [];
    this.tracks.forEach((track, t) =>
      detections.forEach((detection, d) => {
        if (track.class_name !== detection.class_name) return;
        const overlap = iou(track.box, detection.box);
        if (overlap >= this.minIou) pairs.push({ t, d, overlap });
      }),
    );
    pairs.sort((a, b) => b.overlap - a.overlap);
    const usedTracks = new Set<number>();
    const usedDetections = new Set<number>();
    for (const { t, d } of pairs) {
      if (usedTracks.has(t) || usedDetections.has(d)) continue;
      usedTracks.add(t);
      usedDetections.add(d);
      const track = this.tracks[t];
      track.box = detections[d].box;
      track.confidence = detections[d].confidence;
      track.misses = 0;
      track.hits += 1;
      this.confirm(track, events);
    }
    const survivors: Track[] = [];
    this.tracks.forEach((track, t) => {
      if (!usedTracks.has(t)) track.misses += 1;
      if (track.misses > this.maxMisses) {
        if (track.id) events.push({ type: 'exit', track });
      } else {
        survivors.push(track);
      }
    });
    this.tracks = survivors;
    detections.forEach((detection, d) => {
      if (usedDetections.has(d)) return;
      const track: Track = {
        key: this.nextKey++,
        id: 0,
        class_name: detection.class_name,
        box: detection.box,
        confidence: detection.confidence,
        hits: 1,
        misses: 0,
      };
      this.tracks.push(track);
      this.confirm(track, events);
    });
    return events;
  }

  private confirm(track: Track, events: TrackEvent[]) {
    if (track.id || track.hits < this.confirmFrames) return;
    track.id = this.nextId++;
    this.unique.set(track.class_name, (this.unique.get(track.class_name) ?? 0) + 1);
    events.push({ type: 'enter', track });
  }

  visible() {
    return this.tracks.filter((track) => track.id);
  }
}
