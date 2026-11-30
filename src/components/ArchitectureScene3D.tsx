import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Crosshair, Focus, Hand, Maximize2, Minimize2, Minus, Move3D, Plus, RotateCcw } from 'lucide-react';
import type { ArchitectureEdge, ArchitectureNode, TensorSpec } from '../core/types';
import { kindColors } from '../core/layout';
import { cuboidFaces, layoutScene3D, packetProgress, project3D, type SceneComputation, type Vec3 } from '../core/scene3d';
import type { TensorSnapshot } from './TensorArchitecture';
import { fmt } from './ExplorerParts';
import './ArchitectureScene3D.css';

interface Props {
  nodes:ArchitectureNode[];edges:ArchitectureEdge[];specs:TensorSpec[];selected:string|null;
  progress:number;playing:boolean;follow:boolean;computation?:SceneComputation;
  snapshot:(node:ArchitectureNode)=>TensorSnapshot|undefined;
  onPick:(id:string,row?:number,column?:number)=>void;
}
const CELL=19, clamp=(value:number,min:number,max:number)=>Math.max(min,Math.min(max,value));
const polygon=(points:{x:number;y:number}[])=>points.map(point=>`${point.x.toFixed(2)},${point.y.toFixed(2)}`).join(' ');
interface Volume {
  id:string;nodeId?:string;name:string;notation:string;origin:Vec3;color:string;
  values?:number[][];rows:number;columns:number;thickness:number;operand:boolean;parameter?:boolean;
  picked:{row:number;column:number}[];pending:boolean;
}

export default function ArchitectureScene3D({nodes,edges,specs,selected,progress,playing,follow,computation,snapshot,onPick}:Props){
  const root=useRef<HTMLDivElement>(null),svg=useRef<SVGSVGElement>(null),unique=useId().replace(/:/g,'');
  const [viewport,setViewport]=useState({width:1100,height:290}),[yaw,setYaw]=useState(-.3),[pitch,setPitch]=useState(-.38);
  const [camera,setCamera]=useState({zoom:1,x:0,y:0}),[focused,setFocused]=useState(false),[expanded,setExpanded]=useState(false),[mode,setMode]=useState<'orbit'|'pan'>('orbit');
  const [hover,setHover]=useState(''),lastSelected=useRef(selected),moved=useRef(false);
  const drag=useRef<{x:number;y:number;yaw:number;pitch:number;px:number;py:number;mode:'orbit'|'pan'}|null>(null);
  useLayoutEffect(()=>{
    const element=root.current;if(!element)return;
    const measure=()=>{if(element.clientWidth&&element.clientHeight)setViewport({width:element.clientWidth,height:element.clientHeight});};measure();
    const observer=typeof ResizeObserver==='undefined'?null:new ResizeObserver(measure);observer?.observe(element);window.addEventListener('resize',measure);
    return()=>{observer?.disconnect();window.removeEventListener('resize',measure);};
  },[]);
  useEffect(()=>{
    if(follow&&(playing||lastSelected.current!==selected)){setFocused(true);setCamera({zoom:1,x:0,y:0});}
    lastSelected.current=selected;
  },[selected,playing,follow]);
  useEffect(()=>{
    const element=svg.current;if(!element)return;
    const wheel=(event:WheelEvent)=>{
      event.preventDefault();const rect=element.getBoundingClientRect(),x=event.clientX-rect.left-viewport.width/2,y=event.clientY-rect.top-viewport.height/2;
      setCamera(old=>{const zoom=clamp(old.zoom*Math.exp(-event.deltaY*.0015),.2,20),ratio=zoom/old.zoom;return{zoom,x:x-(x-old.x)*ratio,y:y-(y-old.y)*ratio};});
    };
    element.addEventListener('wheel',wheel,{passive:false});return()=>element.removeEventListener('wheel',wheel);
  },[viewport]);
  const layout=useMemo(()=>layoutScene3D(nodes,viewport.width/viewport.height),[nodes,viewport]);
  const volumes:Volume[]=nodes.map(node=>{
    const active=node.id===selected,sample=active&&computation?{values:computation.output.values}:snapshot(node),values=sample?.values;
    const rows=Math.max(1,Math.min(active?8:4,values?.length||4)),columns=Math.max(1,Math.min(active?8:6,values?.[0]?.length||5));
    const position=layout.get(node.id)!,spec=specs.find(spec=>spec.nodeId===node.id),axes=spec?.axes||node.tensorAxes;
    return{id:node.id,nodeId:node.id,name:node.label,notation:spec?.notation||node.shape||(axes?.length?`[${axes.map(axis=>axis.size??axis.label).join(' × ')}]`:'symbolic'),origin:{x:position.x-columns*CELL/2,y:position.y-rows*CELL/2,z:position.z},color:kindColors[node.kind],values,rows,columns,thickness:(axes?.length||0)>2?24:10,operand:false,picked:active&&computation?[computation.output]:[],pending:active&&!!computation&&!computation.output.published};
  });
  const active=volumes.find(volume=>volume.id===selected),anchor=selected?layout.get(selected):undefined;
  if(focused&&anchor&&computation)computation.operands.forEach((operand,i)=>{
    const rows=Math.min(8,operand.values.length),columns=Math.min(8,operand.values[0]?.length||1),count=computation.operands.length;
    const distance=(count-i)*220;
    volumes.push({id:`operand:${operand.id}`,name:operand.label,notation:`example slice · ${operand.values.length} × ${operand.values[0]?.length||0}`,origin:{x:anchor.x-distance-columns*CELL/2,y:anchor.y+distance*Math.sin(-.3)*Math.tan(-.38)-rows*CELL/2,z:anchor.z+32},color:operand.parameter?'#be9ff5':'#79d3c5',values:operand.values,rows,columns,thickness:operand.parameter?17:10,operand:true,parameter:operand.parameter,picked:operand.cells,pending:false});
  });
  const meshes=volumes.map(volume=>{
    const {origin,rows,columns,thickness}=volume;
    const corners=[0,1].flatMap(x=>[0,1].flatMap(y=>[0,1].map(z=>project3D({x:origin.x+columns*CELL*x,y:origin.y+rows*CELL*y,z:origin.z+thickness*z},yaw,pitch))));
    const center=project3D({x:origin.x+columns*CELL/2,y:origin.y+rows*CELL/2,z:origin.z+thickness/2},yaw,pitch);
    return{...volume,center,minX:Math.min(...corners.map(p=>p.x)),maxX:Math.max(...corners.map(p=>p.x)),minY:Math.min(...corners.map(p=>p.y)),maxY:Math.max(...corners.map(p=>p.y)),max:Math.max(.1,...(volume.values?.flat().map(Math.abs)||[1]))};
  });
  const index=new Map(meshes.map(mesh=>[mesh.id,mesh]));
  const framing=focused&&active?meshes.filter(mesh=>mesh.operand||mesh.id===selected):meshes.filter(mesh=>!mesh.operand);
  const minX=Math.min(0,...framing.map(mesh=>mesh.minX))-35,maxX=Math.max(1,...framing.map(mesh=>mesh.maxX))+35;
  const minY=Math.min(...framing.map(mesh=>mesh.minY),0)-35,maxY=Math.max(1,...framing.map(mesh=>mesh.maxY))+45;
  // Focus bounds must exclude the unrelated origin, especially in a folded graph.
  const bounds=focused&&framing.length?{minX:Math.min(...framing.map(mesh=>mesh.minX))-35,maxX:Math.max(...framing.map(mesh=>mesh.maxX))+35,minY:Math.min(...framing.map(mesh=>mesh.minY))-35,maxY:Math.max(...framing.map(mesh=>mesh.maxY))+45}:{minX,maxX,minY,maxY};
  const baseScale=clamp(Math.min((viewport.width-80)/(bounds.maxX-bounds.minX),(viewport.height-42)/(bounds.maxY-bounds.minY)),.025,2),scale=baseScale*camera.zoom;
  const offset={x:viewport.width/2-(bounds.minX+bounds.maxX)/2*scale+camera.x,y:(viewport.height-32)/2-(bounds.minY+bounds.maxY)/2*scale+camera.y};
  function cellPoint(id:string,row:number,column:number){const mesh=index.get(id);if(!mesh)return null;return project3D({x:mesh.origin.x+(column+.5)*CELL,y:mesh.origin.y+(row+.5)*CELL,z:mesh.origin.z+mesh.thickness},yaw,pitch);}
  function zoomBy(factor:number){setCamera(old=>({...old,zoom:clamp(old.zoom*factor,.2,20)}));}
  function fit(){setFocused(false);setCamera({zoom:1,x:0,y:0});}
  function focus(){setFocused(true);setCamera({zoom:1,x:0,y:0});}
  const selectedNode=nodes.find(node=>node.id===selected);
  return <div className={`architecture-scene-3d ${expanded?'expanded':''}`}>
    <div className="a3d-heading"><span><b>3D ARCHITECTURE</b> {focused?'Calculation focus':'Full model'} · {nodes.length} tensors</span><button aria-label={expanded?'Reduce 3D scene':'Expand 3D scene'} onClick={()=>setExpanded(value=>!value)}>{expanded?<Minimize2 size={14}/>:<Maximize2 size={14}/>}<span>{expanded?'Reduce':'Expand'}</span></button></div>
    <div className="a3d-viewport" ref={root}>
      <svg ref={svg} viewBox={`0 0 ${viewport.width} ${viewport.height}`} role="group" aria-label="Synchronized 3D model architecture" tabIndex={0}
        onKeyDown={event=>{if(event.key==='+'||event.key==='=')zoomBy(1.25);else if(event.key==='-')zoomBy(.8);else if(event.key==='0')fit();else if(event.key.toLowerCase()==='f')focus();else if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key)){event.preventDefault();setCamera(old=>({...old,x:old.x+(event.key==='ArrowLeft'?30:event.key==='ArrowRight'?-30:0),y:old.y+(event.key==='ArrowUp'?30:event.key==='ArrowDown'?-30:0)}));}}}
        onPointerDown={event=>{if(event.button!==0)return;moved.current=false;drag.current={x:event.clientX,y:event.clientY,yaw,pitch,px:camera.x,py:camera.y,mode:event.shiftKey?'pan':mode};if(!(event.target as Element).closest('[data-node-id], [data-operand-id]'))event.currentTarget.setPointerCapture?.(event.pointerId);}}
        onPointerMove={event=>{const start=drag.current;if(!start)return;if(Math.abs(event.clientX-start.x)+Math.abs(event.clientY-start.y)>4)moved.current=true;if(start.mode==='pan')setCamera(old=>({...old,x:start.px+event.clientX-start.x,y:start.py+event.clientY-start.y}));else{setYaw(clamp(start.yaw+(event.clientX-start.x)*.005,-1.3,1.3));setPitch(clamp(start.pitch+(event.clientY-start.y)*.005,-1.1,.85));}}}
        onPointerUp={()=>{drag.current=null;}} onPointerCancel={()=>{drag.current=null;}}>
        <defs><pattern id={`${unique}-grid`} width="28" height="28" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".7" fill="#52698455"/></pattern><marker id={`${unique}-arrow`} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7" fill="#9f92bb"/></marker></defs>
        <rect width="100%" height="100%" fill={`url(#${unique}-grid)`}/>
        <g data-testid="architecture-3d-camera" transform={`translate(${offset.x} ${offset.y}) scale(${scale})`}>
          {edges.map((edge,i)=>{
            const from=index.get(edge.source),to=index.get(edge.target);if(!from||!to)return null;
            const linked=edge.target===selected||edge.source===selected,direction=to.center.x>=from.center.x?1:-1,a={x:direction>0?from.maxX+5:from.minX-5,y:from.center.y},b={x:direction>0?to.minX-8:to.maxX+8,y:to.center.y},t=progress,u=1-t;
            const x=u**3*a.x+3*u*u*t*(a.x+65*direction)+3*u*t*t*(b.x-65*direction)+t**3*b.x,y=u**3*a.y+3*u*u*t*(a.y-20)+3*u*t*t*(b.y-20)+t**3*b.y;
            return <g key={i}><path className="a3d-edge" data-source={edge.source} data-target={edge.target} d={`M${a.x},${a.y} C${a.x+65*direction},${a.y-20} ${b.x-65*direction},${b.y-20} ${b.x},${b.y}`} fill="none" stroke={linked?'#e2c692':'#6d7f99'} opacity={focused?.18:linked?.95:.48} strokeWidth={(linked?1.7:1)/scale} markerEnd={`url(#${unique}-arrow)`}><title>{edge.label||'Source tensor dependency'}</title></path>{!focused&&edge.target===selected&&<circle data-testid="architecture-3d-flow-packet" cx={x} cy={y} r={4/scale} fill="#ffdb9e"/>}</g>;
          })}
          {meshes.sort((a,b)=>Number(a.operand)-Number(b.operand)||a.center.depth-b.center.depth).map(mesh=>{
            const selectedMesh=mesh.id===selected,lit=selectedMesh||mesh.operand,opacity=focused&&!lit?.07:1;
            const pick=()=>{if(mesh.nodeId&&!moved.current){focus();onPick(mesh.nodeId);}};
            return <g key={mesh.id} className={`a3d-volume ${lit?'active':''}`} data-testid="architecture-3d-volume" data-node-id={mesh.nodeId} data-operand-id={mesh.operand?mesh.id:undefined} opacity={opacity}>
              {selectedMesh&&<rect x={mesh.minX-8} y={mesh.minY-8} width={mesh.maxX-mesh.minX+16} height={mesh.maxY-mesh.minY+16} rx="5" fill="#f4cc9410" stroke="#f4cc94" strokeWidth={1.4/scale}/>}
              {Array.from({length:mesh.rows*mesh.columns},(_,i)=>i).sort((a,b)=>cellPoint(mesh.id,Math.floor(a/mesh.columns),a%mesh.columns)!.depth-cellPoint(mesh.id,Math.floor(b/mesh.columns),b%mesh.columns)!.depth).map(i=>{
                const row=Math.floor(i/mesh.columns),column=i%mesh.columns,value=mesh.values?.[row]?.[column],picked=mesh.picked.some(cell=>cell.row===row&&cell.column===column),origin={x:mesh.origin.x+column*CELL,y:mesh.origin.y+row*CELL,z:mesh.origin.z};
                const color=picked?'#ffda9f':value!==undefined?(value>=0?mesh.color:'#58b9c0'):mesh.color,intensity=mesh.pending?.18:value===undefined?.18:.28+.58*Math.min(1,Math.abs(value)/mesh.max);
                const point=cellPoint(mesh.id,row,column)!;
                return <g key={i} role={mesh.nodeId?'button':undefined} tabIndex={-1} aria-label={mesh.nodeId?`3D ${mesh.name} row ${row} column ${column}`:undefined} data-cell={`${row},${column}`} data-picked={picked?'true':undefined}
                  onClick={event=>{event.stopPropagation();if(mesh.nodeId&&!moved.current){focus();onPick(mesh.nodeId,row,column);}}}
                  onMouseEnter={()=>setHover(`${mesh.name}[${row}, ${column}] · ${mesh.pending?'pending write':value===undefined?'symbolic value':fmt(value)+' · computed example'}`)} onMouseLeave={()=>setHover('')}>
                  {cuboidFaces(origin,CELL-1.4,CELL-1.4,mesh.thickness,yaw,pitch).map((face,j)=><polygon key={j} points={polygon(face.points)} fill={color} fillOpacity={(picked?.92:intensity)*face.tone} stroke={picked?'#fff1cd':color} strokeOpacity={picked?1:.35} strokeWidth={picked?1.2/scale:.45}/>)}
                  {lit&&scale>1.7&&<text x={point.x} y={point.y+3/scale} textAnchor="middle" fontSize={10/scale} fill={picked?'#271f28':'#f4efff'} pointerEvents="none">{mesh.pending?'·':value===undefined?'·':fmt(value)}</text>}
                  <title>{`${mesh.name}[${row}, ${column}] · ${mesh.pending?'pending write':value===undefined?'symbolic':fmt(value)}`}</title>
                </g>;
              })}
              <g role={mesh.nodeId?'button':undefined} tabIndex={mesh.nodeId?0:undefined} aria-label={mesh.nodeId?`3D tensor ${mesh.name}`:undefined} aria-pressed={mesh.nodeId?selectedMesh:undefined} onClick={pick} onKeyDown={event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();moved.current=false;pick();}}} className="a3d-label">
                <text x={mesh.center.x} y={mesh.maxY+18/scale} textAnchor="middle" fontSize={(lit?12:10)/scale} fill={lit?'#f1e8fc':'#b2c4de'}>{mesh.name.length>(focused&&!lit?16:27)?mesh.name.slice(0,focused&&!lit?15:26)+'…':mesh.name}</text>
                {(lit||scale>.45)&&<text x={mesh.center.x} y={mesh.maxY+33/scale} textAnchor="middle" fontSize={9/scale} fill={mesh.operand?'#8ed5c9':'#8fa6c8'}>{mesh.notation.length>34?mesh.notation.slice(0,33)+'…':mesh.notation}</text>}
                {focused&&lit&&mesh.picked.length>0&&(()=>{
                  const transfer=computation?.transfers.find(transfer=>`operand:${transfer.operandId}`===mesh.id&&progress>=(transfer.start||0)&&progress<=(transfer.end??1));
                  const cell=transfer||mesh.picked[0],value=mesh.values?.[cell.row]?.[cell.column];
                  return <text x={mesh.center.x} y={mesh.maxY+49/scale} textAnchor="middle" fontSize={11/scale} fill="#ffdc9d">[{cell.row}, {cell.column}] = {mesh.pending?'pending':value===undefined?'symbolic':fmt(value)}</text>;
                })()}
              </g>
            </g>;
          })}
          {focused&&computation&&active&&computation.transfers.map((transfer,i)=>{
            const from=cellPoint(`operand:${transfer.operandId}`,transfer.row,transfer.column),to=cellPoint(active.id,computation.output.row,computation.output.column);if(!from||!to)return null;
            const t=packetProgress(progress,transfer);if(transfer.start!==undefined&&(t<=0||t>=1))return null;
            const x=from.x+(to.x-from.x)*t,y=from.y+(to.y-from.y)*t-Math.sin(Math.PI*t)*24;
            return <g key={i}><path d={`M${from.x},${from.y} Q${(from.x+to.x)/2},${(from.y+to.y)/2-48} ${to.x},${to.y}`} fill="none" stroke="#f4ce97" strokeWidth={1/scale} opacity=".65"/><g data-testid="architecture-3d-packet" transform={`translate(${x} ${y})`}><circle r={4.5/scale} fill="#ffe0a3" stroke="#fff5d5" strokeWidth={1/scale}/><text x={8/scale} y={-9/scale} fontSize={11/scale} fill="#ffe5b8">{transfer.label}</text></g></g>;
          })}
        </g>
      </svg>
      <div className="a3d-hint" aria-live="polite">{hover||'Drag to rotate · Shift-drag to pan · scroll to zoom · click a tensor cell'}</div>
      <div className="a3d-camera-controls"><button aria-label="Rotate 3D architecture" title="Orbit · drag" aria-pressed={mode==='orbit'} onClick={()=>setMode('orbit')}><Move3D size={16}/></button><button aria-label="Pan 3D architecture" title="Pan · Shift-drag" aria-pressed={mode==='pan'} onClick={()=>setMode('pan')}><Hand size={15}/></button><i/><button aria-label="Zoom 3D architecture out" title="Zoom out (−)" onClick={()=>zoomBy(.8)}><Minus size={16}/></button><span>{Math.round(camera.zoom*100)}%</span><button aria-label="Zoom 3D architecture in" title="Zoom in (+)" onClick={()=>zoomBy(1.25)}><Plus size={16}/></button><i/><button aria-label="Fit complete 3D architecture" title="Fit the complete model (0)" onClick={fit}><Focus size={16}/></button><button aria-label="Focus active 3D calculation" title="Focus the current calculation (F)" onClick={focus}><Crosshair size={16}/></button><button aria-label="Reset 3D architecture camera" title="Reset camera" onClick={()=>{setYaw(-.3);setPitch(-.38);fit();}}><RotateCcw size={15}/></button></div>
    </div>
    <div className="a3d-current"><span className={playing?'playing':''}/><strong>{computation?.phase.toUpperCase()||'SOURCE TENSOR'}</strong><b>{computation?.title||selectedNode?.label||'Input to output'}</b><small>{computation?`[${computation.output.row}, ${computation.output.column}] · ${computation.output.published?'result':'pending write'}`:'Source shape · example slices'}</small><div className="a3d-phase-progress"><i style={{width:`${progress*100}%`}}/></div></div>
  </div>;
}
