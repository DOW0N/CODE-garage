const PATTERNS = { sit: 40, push: 25, stop: [60, 40, 60], strong: 15 }

/** 진동을 지원하지 않는 브라우저에서는 아무 일도 하지 않는다. */
export function buzz(kind: keyof typeof PATTERNS, on: boolean): void {
  if (on) navigator.vibrate?.(PATTERNS[kind])
}
