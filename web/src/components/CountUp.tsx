import { useEffect, useRef, useState } from 'react';

/** A number that counts up once when it scrolls into view. Shows the final value straight away when motion is
 *  reduced or IntersectionObserver is missing, so the figure is always correct and readable. */
export function CountUp({ value, digits = 1, suffix = '', ms = 1400 }: { value: number; digits?: number; suffix?: string; ms?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const still =
    typeof window === 'undefined' || typeof IntersectionObserver === 'undefined' || !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const [shown, setShown] = useState(still ? value : 0);

  useEffect(() => {
    if (still) {
      setShown(value);
      return;
    }
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e?.isIntersecting) return;
        io.disconnect();
        const t0 = performance.now();
        const tick = (t: number) => {
          const k = Math.min(1, (t - t0) / ms);
          setShown(value * (1 - Math.pow(1 - k, 4)));
          if (k < 1) raf = requestAnimationFrame(tick);
        };
        raf = requestAnimationFrame(tick);
      },
      { rootMargin: '0px 0px -15% 0px' },
    );
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [value, ms, still]);

  return (
    <span ref={ref} aria-label={`${value.toFixed(digits)}${suffix}`}>
      <span aria-hidden="true">
        {shown.toFixed(digits)}
        {suffix}
      </span>
    </span>
  );
}
