type Key = string | number

/** 시드와 키가 같으면 언제나 같은 [0, 1) 값. 호출 순서의 영향을 받지 않는다. */
export function roll(seed: string, ...keys: Key[]): number {
  const text = [seed, ...keys].join('|')
  let h = 0x811c9dc5
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193)
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b)
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
  return ((h ^ (h >>> 16)) >>> 0) / 2 ** 32
}

export function rollInt(seed: string, min: number, max: number, ...keys: Key[]): number {
  return min + Math.floor(roll(seed, ...keys) * (max - min + 1))
}

export function pickWeighted(weights: number[], r: number): number {
  const total = weights.reduce((a, b) => a + b, 0)
  if (!(total > 0)) throw new Error('가중치 합이 0입니다')
  let left = r * total
  for (let i = 0; i < weights.length; i++) {
    left -= weights[i]
    if (left < 0) return i
  }
  return weights.findLastIndex(w => w > 0)
}
