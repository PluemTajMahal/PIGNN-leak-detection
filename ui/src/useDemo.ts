import { useEffect, useRef, useState } from "react";
import type { Demo } from "./types";

export function useDemoData() {
  const [demo, setDemo] = useState<Demo | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetch("./demo_data.json")
      .then((r) => {
        if (!r.ok) throw new Error(`demo_data.json ${r.status}`);
        return r.json();
      })
      .then(setDemo)
      .catch((e) => setError(String(e)));
  }, []);
  return { demo, error };
}

const SPEEDS = [1, 4, 16, 64];

/** Playback clock over the T timesteps. */
export function usePlayback(nSteps: number) {
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speedIdx, setSpeedIdx] = useState(2);
  const raf = useRef<number | null>(null);
  const acc = useRef(0);
  const last = useRef<number | null>(null);

  useEffect(() => {
    if (!playing) {
      last.current = null;
      if (raf.current) cancelAnimationFrame(raf.current);
      return;
    }
    const tick = (now: number) => {
      if (last.current == null) last.current = now;
      const dt = (now - last.current) / 1000;
      last.current = now;
      // base 6 steps/sec, scaled by speed
      acc.current += dt * 6 * SPEEDS[speedIdx];
      if (acc.current >= 1) {
        const adv = Math.floor(acc.current);
        acc.current -= adv;
        setT((prev) => {
          const next = prev + adv;
          if (next >= nSteps - 1) {
            setPlaying(false);
            return nSteps - 1;
          }
          return next;
        });
      }
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current);
    };
  }, [playing, speedIdx, nSteps]);

  return {
    t,
    setT,
    playing,
    toggle: () => setPlaying((p) => !p),
    speed: SPEEDS[speedIdx],
    cycleSpeed: () => setSpeedIdx((i) => (i + 1) % SPEEDS.length),
    jump: (d: number) => setT((p) => Math.max(0, Math.min(nSteps - 1, p + d))),
  };
}
