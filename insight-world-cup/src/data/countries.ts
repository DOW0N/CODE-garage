// 국가 이름과 국기 (flag-icons 코드). 전력값은 비밀이라 서버(supabase/006_rounds.sql)에만 있다.
// kit: 대표팀 유니폼 색 (주색, 보조색, 무늬). 실제 엠블럼·후원사 로고는 넣지 않는다
export interface Kit {
  main: string
  trim: string
  pattern: 'solid' | 'stripes' | 'checker'
}

export const COUNTRIES: Record<string, { name: string; flag: string; kit: Kit }> = {
  BRA: { name: '브라질', flag: 'br' , kit: { main: '#f7d117', trim: '#1a9b4b', pattern: 'solid' } },
  KOR: { name: '대한민국', flag: 'kr' , kit: { main: '#d62828', trim: '#1b1b1b', pattern: 'solid' } },
  JPN: { name: '일본', flag: 'jp' , kit: { main: '#1d3f8f', trim: '#ffffff', pattern: 'solid' } },
  NED: { name: '네덜란드', flag: 'nl' , kit: { main: '#f36c21', trim: '#1b1b1b', pattern: 'solid' } },
  ARG: { name: '아르헨티나', flag: 'ar' , kit: { main: '#75aadb', trim: '#ffffff', pattern: 'stripes' } },
  AUS: { name: '호주', flag: 'au' , kit: { main: '#f6c400', trim: '#00843d', pattern: 'solid' } },
  FRA: { name: '프랑스', flag: 'fr' , kit: { main: '#1f2a5a', trim: '#d62828', pattern: 'solid' } },
  POL: { name: '폴란드', flag: 'pl' , kit: { main: '#ffffff', trim: '#dc143c', pattern: 'solid' } },
  ENG: { name: '잉글랜드', flag: 'gb-eng' , kit: { main: '#ffffff', trim: '#1d2b5a', pattern: 'solid' } },
  SEN: { name: '세네갈', flag: 'sn' , kit: { main: '#ffffff', trim: '#00853f', pattern: 'solid' } },
  POR: { name: '포르투갈', flag: 'pt' , kit: { main: '#b5121b', trim: '#006600', pattern: 'solid' } },
  URU: { name: '우루과이', flag: 'uy' , kit: { main: '#5ea8de', trim: '#1b1b1b', pattern: 'solid' } },
  CRO: { name: '크로아티아', flag: 'hr' , kit: { main: '#e8202a', trim: '#ffffff', pattern: 'checker' } },
  USA: { name: '미국', flag: 'us' , kit: { main: '#ffffff', trim: '#1d2b5a', pattern: 'solid' } },
  MAR: { name: '모로코', flag: 'ma' , kit: { main: '#c1272d', trim: '#006233', pattern: 'solid' } },
  BEL: { name: '벨기에', flag: 'be' , kit: { main: '#c8102e', trim: '#1b1b1b', pattern: 'solid' } },
  GER: { name: '독일', flag: 'de' , kit: { main: '#ffffff', trim: '#1b1b1b', pattern: 'solid' } },
  DEN: { name: '덴마크', flag: 'dk' , kit: { main: '#c8102e', trim: '#ffffff', pattern: 'solid' } },
  ESP: { name: '스페인', flag: 'es' , kit: { main: '#c60b1e', trim: '#f1bf00', pattern: 'solid' } },
  SUI: { name: '스위스', flag: 'ch' , kit: { main: '#d52b1e', trim: '#ffffff', pattern: 'solid' } },
  MEX: { name: '멕시코', flag: 'mx' , kit: { main: '#006847', trim: '#ffffff', pattern: 'solid' } },
  IRN: { name: '이란', flag: 'ir' , kit: { main: '#ffffff', trim: '#da0000', pattern: 'solid' } },
  ITA: { name: '이탈리아', flag: 'it' , kit: { main: '#1f5ba8', trim: '#ffffff', pattern: 'solid' } },
  SRB: { name: '세르비아', flag: 'rs' , kit: { main: '#c6363c', trim: '#ffffff', pattern: 'solid' } },
  COL: { name: '콜롬비아', flag: 'co' , kit: { main: '#fcd116', trim: '#003893', pattern: 'solid' } },
  KSA: { name: '사우디아라비아', flag: 'sa' , kit: { main: '#006c35', trim: '#ffffff', pattern: 'solid' } },
  SWE: { name: '스웨덴', flag: 'se' , kit: { main: '#fecc02', trim: '#006aa7', pattern: 'solid' } },
  UKR: { name: '우크라이나', flag: 'ua' , kit: { main: '#ffd500', trim: '#005bbb', pattern: 'solid' } },
  CAN: { name: '캐나다', flag: 'ca' , kit: { main: '#d80621', trim: '#ffffff', pattern: 'solid' } },
  GHA: { name: '가나', flag: 'gh' , kit: { main: '#ffffff', trim: '#1b1b1b', pattern: 'solid' } },
  TUN: { name: '튀니지', flag: 'tn' , kit: { main: '#e70013', trim: '#ffffff', pattern: 'solid' } },
  QAT: { name: '카타르', flag: 'qa' , kit: { main: '#8a1538', trim: '#ffffff', pattern: 'solid' } },
}

// 카드 내용 속 국가 코드(예: BRA)를 한글 이름으로 바꾸고, 뒤의 조사를 받침에 맞춘다 (브라질은, 우크라이나는)
const PARTICLES: Record<string, [string, string]> = {
  은: ['은', '는'], 는: ['은', '는'], 이: ['이', '가'], 가: ['이', '가'],
  와: ['과', '와'], 과: ['과', '와'], 을: ['을', '를'], 를: ['을', '를'],
}
const hasBatchim = (word: string) => (word.charCodeAt(word.length - 1) - 0xac00) % 28 !== 0
export const withNames = (text: string) =>
  text.replace(/\b([A-Z]{3})(?![A-Za-z])(은|는|이|가|와|과|을|를)?/g, (_, code: string, p?: string) => {
    const name = COUNTRIES[code]?.name ?? code
    return name + (p ? PARTICLES[p][hasBatchim(name) ? 0 : 1] : '')
  })
