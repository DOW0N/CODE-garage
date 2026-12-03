// 국가 이름과 국기 (flag-icons 코드). 전력값은 비밀이라 서버(supabase/006_rounds.sql)에만 있다.
export const COUNTRIES: Record<string, { name: string; flag: string }> = {
  BRA: { name: '브라질', flag: 'br' },
  KOR: { name: '대한민국', flag: 'kr' },
  JPN: { name: '일본', flag: 'jp' },
  NED: { name: '네덜란드', flag: 'nl' },
  ARG: { name: '아르헨티나', flag: 'ar' },
  AUS: { name: '호주', flag: 'au' },
  FRA: { name: '프랑스', flag: 'fr' },
  POL: { name: '폴란드', flag: 'pl' },
  ENG: { name: '잉글랜드', flag: 'gb-eng' },
  SEN: { name: '세네갈', flag: 'sn' },
  POR: { name: '포르투갈', flag: 'pt' },
  URU: { name: '우루과이', flag: 'uy' },
  CRO: { name: '크로아티아', flag: 'hr' },
  USA: { name: '미국', flag: 'us' },
  MAR: { name: '모로코', flag: 'ma' },
  BEL: { name: '벨기에', flag: 'be' },
  GER: { name: '독일', flag: 'de' },
  DEN: { name: '덴마크', flag: 'dk' },
  ESP: { name: '스페인', flag: 'es' },
  SUI: { name: '스위스', flag: 'ch' },
  MEX: { name: '멕시코', flag: 'mx' },
  IRN: { name: '이란', flag: 'ir' },
  ITA: { name: '이탈리아', flag: 'it' },
  SRB: { name: '세르비아', flag: 'rs' },
  COL: { name: '콜롬비아', flag: 'co' },
  KSA: { name: '사우디아라비아', flag: 'sa' },
  SWE: { name: '스웨덴', flag: 'se' },
  UKR: { name: '우크라이나', flag: 'ua' },
  CAN: { name: '캐나다', flag: 'ca' },
  GHA: { name: '가나', flag: 'gh' },
  TUN: { name: '튀니지', flag: 'tn' },
  QAT: { name: '카타르', flag: 'qa' },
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
