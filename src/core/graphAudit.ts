import type { ArchitectureNode, ArchitectureEdge } from './types';

export function auditModelFlow(nodes: ArchitectureNode[], edges: ArchitectureEdge[], inputId: string, outputId: string) {
  const fromInput = new Set<string>(), toOutput = new Set<string>(), visiting = new Set<string>(), visited = new Set<string>();
  function walk(id: string, reverse: boolean, found: Set<string>) { if (found.has(id)) return; found.add(id); for (const edge of edges.filter(edge => (reverse ? edge.target : edge.source) === id)) walk(reverse ? edge.source : edge.target, reverse, found); }
  walk(inputId, false, fromInput); walk(outputId, true, toOutput);
  let cycles = false;
  function cycle(id: string) { if (visiting.has(id)) { cycles = true; return; } if (visited.has(id)) return; visiting.add(id); for (const edge of edges.filter(edge => edge.source === id)) cycle(edge.target); visiting.delete(id); visited.add(id); }
  nodes.forEach(node => cycle(node.id));
  return { disconnected: nodes.filter(node => !fromInput.has(node.id) || !toOutput.has(node.id)).map(node => node.id), cycles };
}
