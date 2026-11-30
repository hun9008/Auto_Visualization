import type { ArchitectureNode } from './types';

export interface Vec3 { x: number; y: number; z: number }
export interface ProjectedPoint { x: number; y: number; depth: number }
export interface SceneOperand { id: string; label: string; values: number[][]; cells: {row:number;column:number}[]; parameter?: boolean }
export interface SceneTransfer { operandId: string; row: number; column: number; label: string; start?: number; end?: number }
export interface SceneComputation {
  key: string; phase: string; title: string; formula: string;
  output: {values:number[][];row:number;column:number;published:boolean};
  operands: SceneOperand[]; transfers: SceneTransfer[];
}
export interface SceneGraph { nodes: ArchitectureNode[]; edges: {source:string;target:string;label?:string}[]; selected: string | null }
export function project3D(point: Vec3, yaw: number, pitch: number): ProjectedPoint {
  const x=point.x*Math.cos(yaw)+point.z*Math.sin(yaw), z=-point.x*Math.sin(yaw)+point.z*Math.cos(yaw);
  return {x,y:point.y*Math.cos(pitch)-z*Math.sin(pitch),depth:point.y*Math.sin(pitch)+z*Math.cos(pitch)};
}
/** Fold long source graphs onto a continuous, serpentine model floor. Edges retain
 * their real endpoints; model state occupies a separate depth lane. */
export function layoutScene3D(nodes: ArchitectureNode[],aspect=4) {
  const columns=Math.min(24,Math.max(4,Math.ceil(Math.sqrt(nodes.length*aspect*190/225))));
  return new Map(nodes.map((node,i)=>{
    const row=Math.floor(i/columns),column=row%2?columns-1-i%columns:i%columns;
    // Compensate for the default camera tilt so long rows do not turn into
    // diagonals that force the entire model to shrink into the middle.
    return [node.id,{x:column*225,y:row*190-column*225*Math.sin(-.3)*Math.tan(-.38),z:node.flowRole==='state'?-55:node.kind==='input'?-18:node.kind==='output'?28:0}];
  }));
}
export function cuboidFaces(origin: Vec3, width:number, height:number, depth:number, yaw:number,pitch:number) {
  const x0=origin.x,x1=x0+width,y0=origin.y,y1=y0+height,z0=origin.z,z1=z0+depth;
  const x=-Math.sin(yaw)*Math.cos(pitch)>0?x1:x0,y=Math.sin(pitch)>0?y1:y0,z=Math.cos(yaw)*Math.cos(pitch)>0?z1:z0;
  const face=(points:Vec3[],tone:number)=>({points:points.map(point=>project3D(point,yaw,pitch)),tone});
  return [
    face([{x,y:y0,z:z0},{x,y:y1,z:z0},{x,y:y1,z:z1},{x,y:y0,z:z1}],.5),
    face([{x:x0,y,z:z0},{x:x1,y,z:z0},{x:x1,y,z:z1},{x:x0,y,z:z1}],.7),
    face([{x:x0,y:y0,z},{x:x1,y:y0,z},{x:x1,y:y1,z},{x:x0,y:y1,z}],1),
  ].sort((a,b)=>a.points.reduce((sum,p)=>sum+p.depth,0)-b.points.reduce((sum,p)=>sum+p.depth,0));
}
export function packetProgress(progress:number,transfer:SceneTransfer) {
  return Math.max(0,Math.min(1,(progress-(transfer.start||0))/Math.max(.00001,(transfer.end??1)-(transfer.start||0))));
}
