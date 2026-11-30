// @vitest-environment jsdom
import { useMemo, useState } from 'react';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { buildStaticArchitecture } from '../../server/source';
import { buildModelFlow } from '../core/modelFlow';
import { describeTensors } from '../core/tensors';
import { createDemoGraph, runPropagation } from '../core/propagation';
import { resnetFixture, transformerFixture } from '../core/neuralFixtures';
import type { ModelProject } from '../core/types';
import ModelExplorer from './ModelExplorer';
import { fmt } from './ExplorerParts';
let projects: ModelProject[];
let callbacks=new Map<number,FrameRequestCallback>(),serial=0;
beforeAll(()=>{projects=[resnetFixture,transformerFixture].map(code=>{const source={code,lineCount:code.split('\n').length,modelPath:'model.py',repoUrl:'',ref:'',rawUrl:'',commitSha:''},staticAnalysis=JSON.parse(execFileSync('python3',['-I',resolve('server/python_ast.py')],{input:code,encoding:'utf8'}));return{id:'example',createdAt:'',input:{repoUrl:'',modelPath:'model.py'},source,staticAnalysis,architecture:buildStaticArchitecture(source,staticAnalysis)};});});
beforeEach(()=>{callbacks=new Map();serial=0;vi.stubGlobal('requestAnimationFrame',vi.fn((callback:FrameRequestCallback)=>{const id=++serial;callbacks.set(id,callback);return id;}));vi.stubGlobal('cancelAnimationFrame',vi.fn((id:number)=>callbacks.delete(id)));});
afterEach(()=>{cleanup();vi.unstubAllGlobals();});
function tick(time:number){act(()=>{const pending=[...callbacks.values()];callbacks.clear();pending.forEach(callback=>callback(time));});}
const gnn:ModelProject={id:'graph',createdAt:'',input:{repoUrl:'',modelPath:'lightgcn.py'},source:{code:'class LightGCN:\n def forward(self):\n  x = self.embedding()\n  x = torch.sparse.mm(self.norm_adj, x)\n  x = torch.mean(torch.stack(x), dim=1)\n  scores = torch.matmul(x, x.T)\n  return scores',lineCount:7,repoUrl:'',modelPath:'lightgcn.py',ref:'',rawUrl:'',commitSha:''},staticAnalysis:{classes:[{name:'LightGCN',line:1,bases:[]}],methods:[],symbols:[],forwardOperations:[],warnings:[]},architecture:{title:'LightGCN',summary:'',mode:'static',limitations:[],nodes:[{id:'input',kind:'input',label:'Inputs',details:'Inputs',description:'',shape:null,sourceLines:[2]},{id:'message',kind:'propagation',label:'Message passing',details:'x = torch.sparse.mm(self.norm_adj, x)',description:'',shape:null,sourceLines:[4]},{id:'combine',kind:'aggregation',label:'Combine',details:'x = torch.mean(torch.stack(x), dim=1)',description:'',shape:null,sourceLines:[5]},{id:'score',kind:'scoring',label:'Scores',details:'scores = torch.matmul(x, x.T)',description:'',shape:null,sourceLines:[6]},{id:'output',kind:'output',label:'Output',details:'return scores',description:'',shape:null,sourceLines:[7]}],edges:[]}};
function Workspace({project,entry,active=true}:{project:ModelProject;entry?:string;active?:boolean}){
  const flow=useMemo(()=>entry?buildModelFlow(project,entry):null,[project,entry]),visual=useMemo(()=>({...project,architecture:flow?.architecture||project.architecture}),[project,flow]),specs=useMemo(()=>describeTensors(visual),[visual]);
  const [selected,setSelected]=useState<string|null>(null);
  return <ModelExplorer project={visual} nodes={visual.architecture.nodes} edges={visual.architecture.edges} specs={specs} selected={selected} entry={entry||null} active={active} onSelect={setSelected}/>;
}
it('links the complete architecture, layer nodes, adjacency row, arithmetic and source in one workspace',async()=>{
  const user=userEvent.setup();render(<Workspace project={gnn}/>);
  expect(screen.getByRole('region',{name:'Complete model architecture'})).toBeTruthy();
  expect(screen.getByRole('region',{name:'Inline node calculation'})).toBeTruthy();
  await user.click(screen.getByRole('button',{name:'Explore layer 1 node User B'}));
  expect(screen.getByRole('heading',{name:'Layer 1: send messages to User B'})).toBeTruthy();
  await user.click(screen.getByRole('button',{name:'Explore feature 2'}));
  await user.click(screen.getByRole('button',{name:'Normalized adjacency row 0 column 3'}));
  expect(screen.getByRole('heading',{name:'Layer 1: send messages to User A'})).toBeTruthy();
  await user.click(screen.getByRole('button',{name:'Sum neighbors'}));
  const run=runPropagation(createDemoGraph(),'lightgcn',2);
  expect(screen.getByTestId('explorer-accumulator').textContent).toBe(fmt(run.layers[0].aggregated[0][2]));
  expect(screen.getByText(/L4 · x = torch.sparse.mm/)).toBeTruthy();
  expect(document.querySelectorAll('.ex-graph-node')).toHaveLength(21);
});
it('moves message packets on the shared clock, freezes exactly, and pauses when hidden',async()=>{
  const user=userEvent.setup(),{rerender}=render(<Workspace project={gnn}/>);
  await user.click(screen.getByRole('button',{name:'Send messages'}));await user.click(screen.getByRole('button',{name:'Play explorer'}));tick(0);tick(100);
  const transform=()=>screen.getAllByTestId('explorer-message')[0].getAttribute('transform'),first=transform();tick(200);expect(transform()).not.toBe(first);
  await user.click(screen.getByRole('button',{name:'Pause explorer'}));const paused=transform();tick(350);expect(transform()).toBe(paused);
  await user.click(screen.getByRole('button',{name:'Play explorer'}));rerender(<Workspace project={gnn} active={false}/>);tick(500);expect(callbacks.size).toBe(0);
});
it('recomputes the final score after editing one input or toggling an edge',async()=>{
  const user=userEvent.setup();render(<Workspace project={gnn}/>);
  const end=()=>{const slider=screen.getByRole('slider',{name:'Explorer timeline'}) as HTMLInputElement;fireEvent.change(slider,{target:{value:slider.max}});};end();
  const before=screen.getByTestId('explorer-score').textContent;
  await user.click(screen.getByText('Edit the example inputs'));
  fireEvent.change(screen.getByRole('spinbutton',{name:'User A example feature 0'}),{target:{value:'1.8'}});end();
  const graph=createDemoGraph();graph.nodes[0].features[0]=1.8;const expected=runPropagation(graph,'lightgcn',2).scores.find(score=>score.userIndex===0&&score.itemIndex===3)!;
  expect(screen.getByTestId('explorer-score').textContent).toBe(fmt(expected.value));expect(screen.getByTestId('explorer-score').textContent).not.toBe(before);
  await user.click(screen.getByRole('button',{name:'Example edge User A Graph item'}));end();expect(screen.getByTestId('explorer-score').textContent).not.toBe(fmt(expected.value));
});
it.each(['ResNet.resnet18','Transformer.forward'])('%s shows a source-linked numeric operation in the same architecture and reaches one output',async entry=>{
  const user=userEvent.setup();render(<Workspace project={projects[entry.startsWith('ResNet')?0:1]} entry={entry}/>);
  await user.click(screen.getByRole('button',{name:entry.startsWith('ResNet')?'Convolution':'Attention scores'}));
  expect(screen.getByRole('region',{name:'Complete model architecture'})).toBeTruthy();
  expect(screen.getByText(/L\d+ · /)).toBeTruthy();
  await user.click(screen.getByRole('button',{name:'Multiply'}));
  await user.click(screen.getByRole('button',{name:'Play explorer'}));tick(0);tick(200);
  const moving=screen.getByTestId('neural-example-packet').getAttribute('transform');
  tick(300);expect(screen.getByTestId('neural-example-packet').getAttribute('transform')).not.toBe(moving);
  await user.click(screen.getByRole('button',{name:'Pause explorer'}));const paused=screen.getByTestId('neural-example-packet').getAttribute('transform');tick(500);expect(screen.getByTestId('neural-example-packet').getAttribute('transform')).toBe(paused);
  await user.click(screen.getByRole('button',{name:'Write result'}));
  const result=screen.getByTestId('neural-example-result').textContent;expect(result).not.toBe('—');
  const slider=screen.getByRole('slider',{name:'Explorer timeline'}) as HTMLInputElement;fireEvent.change(slider,{target:{value:slider.max}});
  expect(screen.getByRole('heading',{name:'Source procedure complete'})).toBeTruthy();expect(screen.getByText('Final example output')).toBeTruthy();
});
it('unfolds source block tensors and traces a chosen cell without a second view',async()=>{
  const user=userEvent.setup(), project=projects[1], entry='Transformer.forward';
  const flow=buildModelFlow(project,entry)!;
  const block=flow.architecture.nodes.find(node=>node.programSteps?.some(step=>step.operator==='matmul'))!;
  render(<Workspace project={project} entry={entry}/>);
  await user.click(screen.getByRole('button',{name:`Select tensor ${block.label}`}));
  const internal=screen.getByRole('region',{name:'Tensors inside selected block'});
  const query=within(internal);
  expect(query.getByRole('button',{name:'Select tensor Scaled QKᵀ scores'})).toBeTruthy();
  expect(internal.textContent).not.toContain('shape not resolved');
  expect(internal.querySelectorAll('.ta-external-input').length).toBeGreaterThan(0);
  await user.click(query.getByRole('button',{name:'Scaled QKᵀ scores tensor row 0 column 1'}));
  expect(query.getByRole('button',{name:'Output values row 0 column 1'}).getAttribute('aria-pressed')).toBe('true');
  expect(screen.getAllByRole('slider',{name:'Explorer timeline'})).toHaveLength(1);
  expect(screen.getByTestId('inline-tensor-calculation').contains(screen.getByTestId('internal-tensor-calculation'))).toBe(true);
  await user.click(screen.getByRole('button',{name:'Collapse calculation'}));
  expect(screen.queryByRole('region',{name:'Tensors inside selected block'})).toBeNull();
  expect(screen.getAllByRole('button',{name:/^Select tensor /})).toHaveLength(flow.architecture.nodes.length);
  await user.click(screen.getByRole('button',{name:'Show calculation'}));
  expect(screen.getByRole('button',{name:'Output values row 0 column 1'}).getAttribute('aria-pressed')).toBe('true');
});
it('links a score tensor cell to that user and item, and leaves unmatched inputs symbolic',async()=>{
  const user=userEvent.setup();render(<Workspace project={gnn}/>);
  expect(screen.queryByRole('button',{name:'Inputs tensor row 0 column 0'})).toBeNull();
  await user.click(screen.getByRole('button',{name:'Scores tensor row 1 column 2'}));
  expect((screen.getByRole('combobox',{name:'Scored item'}) as HTMLSelectElement).value).toBe('5');
  const expected=runPropagation(createDemoGraph(),'lightgcn',2).scores.find(score=>score.userIndex===1&&score.itemIndex===5)!;
  expect(screen.getByTestId('explorer-score').textContent).toBe(fmt(expected.value));
});
it('opens the old navigator on demand and lets the 3D camera rotate, zoom, fit and pick a tensor cell',async()=>{
  const user=userEvent.setup();render(<Workspace project={gnn}/>);
  expect(screen.queryByLabelText('Entire architecture navigator')).toBeNull();
  await user.click(screen.getByRole('button',{name:'Reference map'}));
  expect(screen.getByLabelText('Entire architecture navigator')).toBeTruthy();
  await user.click(screen.getByRole('button',{name:'Reference map'}));
  const scene=screen.getByRole('group',{name:'Synchronized 3D model architecture'}),camera=()=>screen.getByTestId('architecture-3d-camera').getAttribute('transform');
  const initial=camera();await user.click(screen.getByRole('button',{name:'Zoom 3D architecture in'}));expect(camera()).not.toBe(initial);
  await user.click(screen.getByRole('button',{name:'Reset 3D architecture camera'}));expect(camera()).toBe(initial);
  const shape=()=>scene.querySelector('polygon')?.getAttribute('points');const before=shape();
  fireEvent.pointerDown(scene,{button:0,pointerId:1,clientX:50,clientY:50});fireEvent.pointerMove(scene,{pointerId:1,clientX:120,clientY:90});fireEvent.pointerUp(scene,{pointerId:1});
  expect(shape()).not.toBe(before);expect(shape()).not.toContain('NaN');
  // Start a fresh pointer gesture after the orbit, then choose an output cell.
  fireEvent.pointerDown(scene,{button:0,pointerId:2,clientX:120,clientY:90});fireEvent.pointerUp(scene,{pointerId:2});
  await user.click(screen.getByRole('button',{name:'3D Message passing row 1 column 2'}));
  expect(screen.getByRole('heading',{name:'Layer 1: send messages to User B'})).toBeTruthy();
  expect(screen.getByRole('button',{name:'Explore feature 2'}).getAttribute('aria-pressed')).toBe('true');
  expect(screen.getAllByRole('slider',{name:'Explorer timeline'})).toHaveLength(1);
});
it('moves 3D operands and lower message packets on one clock and freezes both exactly',async()=>{
  const user=userEvent.setup();render(<Workspace project={gnn}/>);
  await user.click(screen.getByRole('button',{name:'Send messages'}));await user.click(screen.getByRole('button',{name:'Play explorer'}));tick(0);tick(100);
  const packet=()=>screen.getAllByTestId('architecture-3d-packet')[0].getAttribute('transform'),message=()=>screen.getAllByTestId('explorer-message')[0].getAttribute('transform');
  const first=[packet(),message()];tick(200);expect([packet(),message()]).not.toEqual(first);
  await user.click(screen.getByRole('button',{name:'Pause explorer'}));const frozen=[packet(),message()];tick(350);expect([packet(),message()]).toEqual(frozen);
  expect(callbacks.size).toBe(0);
  // Seeking the single player also updates the 3D phase and the lower calculation.
  await user.click(screen.getByRole('button',{name:'Sum neighbors'}));expect(screen.queryByTestId('architecture-3d-packet')).toBeNull();
  expect(document.querySelector('.a3d-current')?.textContent).toContain('AGGREGATE');
});
it.each(['ResNet.resnet18','Transformer.forward'])('%s keeps the active internal 3D operation and its lower numeric trace synchronized',async entry=>{
  const user=userEvent.setup();render(<Workspace project={projects[entry.startsWith('ResNet')?0:1]} entry={entry}/>);
  await user.click(screen.getByRole('button',{name:entry.startsWith('ResNet')?'Convolution':'Attention scores'}));
  await user.click(screen.getByRole('button',{name:'Multiply'}));
  await user.click(screen.getByRole('button',{name:'Play explorer'}));tick(0);tick(100);
  const transform=()=>screen.getAllByTestId('architecture-3d-packet')[0].getAttribute('transform'),first=transform();tick(200);expect(transform()).not.toBe(first);
  await user.click(screen.getByRole('button',{name:'Pause explorer'}));const paused=transform();tick(400);expect(transform()).toBe(paused);
  expect(document.querySelector('.a3d-volume.active[data-node-id]')).toBeTruthy();
  if(entry.startsWith('Transformer')){await user.click(screen.getByRole('button',{name:'3D Scaled QKᵀ scores row 0 column 1'}));expect(screen.getByRole('button',{name:'Output values row 0 column 1'}).getAttribute('aria-pressed')).toBe('true');}
  expect(screen.getAllByRole('slider',{name:'Explorer timeline'})).toHaveLength(1);
});
