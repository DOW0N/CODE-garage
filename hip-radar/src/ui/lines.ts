import lines from '../../lines.json'

export const lineOf = (name: string) => Object.values(lines).find(l => l.name === name)!
