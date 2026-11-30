import { expect, it } from 'vitest';
import { createDemoGraph, runPropagation } from './propagation';
import { evaluateExampleOperator } from './neuralExample';
import { gnnSceneTrace, neuralSceneTrace } from './sceneTrace';
import { cuboidFaces, layoutScene3D, packetProgress, project3D } from './scene3d';
import type { ArchitectureNode, NeuralStep } from './types';
import type { ExecutionFrame } from './execution';

it('keeps the 3D GNN messages on the same inputs, weights and time segments as the calculation',()=>{
  const run=runPropagation(createDemoGraph(),'lightgcn',2),frame=run.frames.find(frame=>frame.phase==='message'&&frame.targetIndex===1&&frame.layer===2)!;
  const trace=gnnSceneTrace(run,frame,1,2,5),messages=run.layers[1].messages.filter(message=>message.targetIndex===1);
  expect(trace.operands[0].values).toBe(run.layers[1].input);
  expect(trace.operands[1].values).toBe(run.normalizedAdjacency);
  expect(trace.output.values).toBe(run.layers[1].aggregated);
  expect(trace.output).toMatchObject({row:1,column:2,published:false});
  messages.forEach((message,i)=>{
    const [feature,weight]=trace.transfers.slice(i*2,i*2+2);
    expect(trace.operands[0].values[feature.row][feature.column]).toBe(message.input[2]);
    expect(trace.operands[1].values[weight.row][weight.column]).toBe(message.weight);
    expect(packetProgress((i+.5)/messages.length,feature)).toBeCloseTo(.5);
  });
});
it('traces the chosen attention output to the correct Q and K cells and waits for write',()=>{
  const step={operator:'matmul',label:'Scores',parameters:{attentionStage:'scores'},inputNames:['Q','K'],axes:[],sourceLines:[1],expression:'q @ k.T'} as NeuralStep;
  const operation=evaluateExampleOperator('scores',step,[{shape:[1,1,2,2],values:[1,2,3,4]},{shape:[1,1,3,2],values:[2,1,4,3,6,5]}]);
  const frame={phase:'multiply',title:'Scores · dot-product term 1',formula:'Q × K',operatorStep:step} as ExecutionFrame;
  const trace=neuralSceneTrace(operation,frame,0,{row:1,column:2});
  expect(trace.operands[0].cells).toEqual([{row:1,column:1}]);
  expect(trace.operands[1].cells).toEqual([{row:2,column:1}]);
  expect(trace.transfers.map(transfer=>transfer.label)).toEqual(['4','5']);
  expect(trace.output.published).toBe(false);
  expect(neuralSceneTrace(operation,{...frame,phase:'write'},0,{row:1,column:2}).output.published).toBe(true);
});
it('uses the selected convolution pixel, stride and kernel index for its 3D operand trace',()=>{
  const step={operator:'conv2d',label:'Conv',parameters:{kernelH:2,kernelW:2,strideH:2,strideW:2,paddingH:0,paddingW:0,dilationH:1,dilationW:1},inputNames:['Image'],axes:[],sourceLines:[1],expression:'conv(x)'} as NeuralStep;
  const operation=evaluateExampleOperator('conv',step,[{shape:[1,1,4,4],values:Array.from({length:16},(_,i)=>i+1)}]);
  const trace=neuralSceneTrace(operation,{phase:'multiply',title:'kernel term',formula:'W[0,0,1,0]'} as ExecutionFrame,0,{row:1,column:1});
  expect(trace.operands[0].cells).toEqual([{row:3,column:2}]);expect(trace.operands[1].cells).toEqual([{row:1,column:0}]);
  expect(trace.transfers[0].label).toBe('15');
});
it('fits long model rows to the viewport aspect and projects genuine depth under camera rotation',()=>{
  const nodes=Array.from({length:21},(_,i)=>({id:String(i),kind:'operation'} as ArchitectureNode));
  const narrow=layoutScene3D(nodes,2),wide=layoutScene3D(nodes,7);
  const extent=(positions:Map<string,{x:number;y:number}>)=>Math.max(...[...positions.values()].map(p=>p.x))-Math.min(...[...positions.values()].map(p=>p.x));
  expect(extent(wide)).toBeGreaterThan(extent(narrow));
  const point={x:15,y:20,z:30};expect(project3D(point,-.3,-.38)).not.toEqual(project3D(point,.5,.2));
  expect(cuboidFaces(point,30,40,15,-.3,-.38)).toHaveLength(3);
  for(const face of cuboidFaces(point,30,40,15,-.3,-.38))expect(face.points.every(point=>Object.values(point).every(Number.isFinite))).toBe(true);
});
