import type { ArchitectureEdge, ArchitectureNode, OperationKind } from './types';
export const kindLabels: Record<OperationKind, string> = {
  input: 'Input', embedding: 'Embedding', linear: 'Linear', propagation: 'Propagation', activation: 'Activation',
  aggregation: 'Aggregation', fusion: 'Fusion', normalization: 'Normalization', scoring: 'Scoring', output: 'Output', operation: 'Operation',
};
export const kindColors: Record<OperationKind, string> = {
  input: '#72cbb7', embedding: '#aa9afc', linear: '#92b8f5', propagation: '#aa9afc', activation: '#f6bd78',
  aggregation: '#76b9ed', fusion: '#ed9abe', normalization: '#75ceba', scoring: '#f6bd78', output: '#72cbb7', operation: '#a4adc5',
};
/** Condense strongly connected components before ranking, so loops cannot stall layout. */
export function layoutGraph(nodes: ArchitectureNode[], edges: ArchitectureEdge[]) {
  const ids = new Set(nodes.map(n => n.id));
  const next = new Map(nodes.map(n => [n.id, edges.filter(e => e.source === n.id && ids.has(e.target)).map(e => e.target)]));
  const index = new Map<string, number>(), low = new Map<string, number>(), stack: string[] = [], onStack = new Set<string>();
  const components: string[][] = []; let cursor = 0;
  function visit(id: string) {
    index.set(id, cursor); low.set(id, cursor++); stack.push(id); onStack.add(id);
    for (const to of next.get(id) || []) {
      if (!index.has(to)) { visit(to); low.set(id, Math.min(low.get(id)!, low.get(to)!)); }
      else if (onStack.has(to)) low.set(id, Math.min(low.get(id)!, index.get(to)!));
    }
    if (low.get(id) === index.get(id)) {
      const component: string[] = []; let top: string;
      do { top = stack.pop()!; onStack.delete(top); component.push(top); } while (top !== id);
      components.push(component);
    }
  }
  nodes.forEach(n => { if (!index.has(n.id)) visit(n.id); });
  const membership = new Map<string, number>(); components.forEach((c, i) => c.forEach(id => membership.set(id, i)));
  const ranks = components.map(() => 0);
  // Tarjan emits dependencies in reverse topological order.
  for (let i = components.length - 1; i >= 0; i--) {
    for (const id of components[i]) for (const to of next.get(id) || []) {
      const j = membership.get(to)!; if (i !== j) ranks[j] = Math.max(ranks[j], ranks[i] + 1);
    }
  }
  const maxRank = Math.max(0, ...ranks);
  // In an end-to-end view, place state prerequisites beside their consumers.
  // Keeping every parameter in one tall input column makes the whole model unreadably small.
  const localState = new Set(nodes.some(node => node.flowRole === 'entry') ? nodes.filter(node => node.flowRole === 'state').map(node => node.id) : []);
  const columns = new Map<number, ArchitectureNode[]>();
  nodes.filter(node => !localState.has(node.id)).forEach(n => { const rank = ranks[membership.get(n.id)!]; columns.set(rank, [...columns.get(rank) || [], n]); });
  const rowCount = Math.max(1, ...Array.from(columns.values(), c => c.length));
  const width = Math.max(850, (maxRank + 1) * 280 + 80);
  let height = Math.max(480, rowCount * 144 + 80);
  const positions = new Map<string, { x: number; y: number }>();
  columns.forEach((column, rank) => column.forEach((node, i) => positions.set(node.id, {
    x: maxRank === 0 ? width / 2 - 106 : 50 + rank * 280,
    y: (height - column.length * 144) / 2 + i * 144,
  })));
  const stateSlots = new Map<number, number>();
  nodes.filter(node => localState.has(node.id)).forEach(node => {
    const consumers = edges.filter(edge => edge.source === node.id).map(edge => positions.get(edge.target)).filter((position): position is { x: number; y: number } => !!position);
    if (!consumers.length) { positions.set(node.id, { x: 50, y: 0 }); return; }
    const target = [...consumers].sort((a, b) => a.x - b.x)[0];
    const slot = stateSlots.get(target.x) || 0; stateSlots.set(target.x, slot + 1);
    positions.set(node.id, { x: target.x - 110, y: target.y + (slot % 2 === 0 ? -1 : 1) * (125 + Math.floor(slot / 2) * 144) });
  });
  if (localState.size) {
    const shift = Math.max(0, 30 - Math.min(...[...positions.values()].map(position => position.y)));
    for (const position of positions.values()) position.y += shift;
    height = Math.max(height, ...[...positions.values()].map(position => position.y + 174));
  }
  return { positions, width, height };
}
