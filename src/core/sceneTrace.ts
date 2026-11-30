import type { ExecutionFrame } from './execution';
import { exampleMatrix, type ExampleOperation } from './neuralExample';
import type { PropagationFrame, PropagationRun } from './types';
import type { SceneComputation, SceneOperand } from './scene3d';

export function neuralSceneTrace(operation:ExampleOperation,frame:ExecutionFrame,head:number,cell:{row:number;column:number}):SceneComputation {
  const {step,inputs,output,weights}=operation,op=step.operator,values=exampleMatrix(output,head);
  const row=Math.min(cell.row,values.length-1),column=Math.min(cell.column,values[0].length-1);
  const matrices=inputs.map(tensor=>exampleMatrix(tensor,head));
  const term=Number(frame.title.match(/(?:i=|term )(\d+)/)?.[1]||0);
  const operands:SceneOperand[]=matrices.map((values,i)=>({id:`input-${i}`,label:op==='matmul'?(i===0?(step.parameters.attentionStage==='scores'?'Q':'Attention A'):(step.parameters.attentionStage==='scores'?'K':'V')):op==='add'?(i===0?'Main branch':'Shortcut'):step.inputNames[i]||`Input ${i+1}`,values,cells:[]}));
  if(weights)operands.push({id:'parameter',label:op==='conv2d'?'Kernel K · example':'Weights W · example',values:exampleMatrix(weights),cells:[],parameter:true});
  if(op==='conv2d'&&weights){
    const match=frame.formula.match(/W\[\d+,\d+,(\d+),(\d+)\]/),u=Number(match?.[1]||0),v=Number(match?.[2]||0),p=step.parameters;
    operands[0].cells=[{row:row*Number(p.strideH)+u*Number(p.dilationH)-Number(p.paddingH),column:column*Number(p.strideW)+v*Number(p.dilationW)-Number(p.paddingW)}];
    operands.at(-1)!.cells=[{row:u,column:v}];
    const selected=operands[0].cells[0];
    if(matrices[0][selected.row]?.[selected.column]===undefined)operands.push({id:'padding',label:'Zero padding',values:[[0]],cells:[{row:0,column:0}]});
  }else if(op==='linear'&&weights){operands[0].cells=[{row,column:Math.min(term,matrices[0][0].length-1)}];operands.at(-1)!.cells=[{row:column,column:Math.min(term,weights.shape[1]-1)}];}
  else if(op==='matmul'){
    const k=Math.min(term,matrices[0][0].length-1);operands[0].cells=[{row,column:k}];
    operands[1].cells=[step.parameters.attentionStage==='scores'?{row:column,column:k}:{row:k,column}];
  }else if(op==='add')operands.forEach(operand=>operand.cells=[{row,column}]);
  else operands.forEach(operand=>operand.cells=op==='layernorm'||op==='softmax'?operand.values[Math.min(row,operand.values.length-1)].map((_,column)=>({row:Math.min(row,operand.values.length-1),column})):[{row:Math.min(row,operand.values.length-1),column:Math.min(column,operand.values[0].length-1)}]);
  const moving=frame.phase==='multiply'||frame.phase==='accumulate';
  return {key:operation.id,phase:frame.phase,title:frame.title,formula:frame.formula,output:{values,row,column,published:frame.phase==='write'},operands,
    transfers:moving?operands.flatMap(operand=>operand.cells.filter(cell=>operand.values[cell.row]?.[cell.column]!==undefined).map(cell=>({operandId:operand.id,...cell,label:String(Number(operand.values[cell.row][cell.column].toFixed(3)))}))):[]};
}

export function gnnSceneTrace(run:PropagationRun,frame:PropagationFrame,target:number,feature:number,candidate:number):SceneComputation {
  const layer=run.layers[Math.max(0,frame.layer-1)],incoming=layer.messages.filter(message=>message.targetIndex===target),phase=frame.phase;
  const base={key:frame.id,phase,title:frame.title,formula:frame.description};
  if(phase==='score'||phase==='complete'){
    const user=run.graph.nodes[target].kind==='user'?target:0,score=run.scores.find(score=>score.userIndex===user&&score.itemIndex===candidate)!.value;
    const operands=[{id:'user',label:run.graph.nodes[user].label,values:[run.finalEmbeddings[user]],cells:[{row:0,column:feature}]},{id:'item',label:run.graph.nodes[candidate].label,values:[run.finalEmbeddings[candidate]],cells:[{row:0,column:feature}]}];
    return {...base,output:{values:[[score]],row:0,column:0,published:true},operands,transfers:phase==='score'?operands.map(operand=>({operandId:operand.id,row:0,column:feature,label:String(Number(operand.values[0][feature].toFixed(3)))})):[]};
  }
  if(phase==='input'||phase==='normalize')return {...base,output:{values:phase==='input'?run.embeddings[0]:run.normalizedAdjacency,row:target,column:phase==='input'?feature:incoming[0]?.sourceIndex||0,published:true},operands:[],transfers:[]};
  if(phase==='combine')return {...base,output:{values:run.finalEmbeddings,row:target,column:feature,published:true},operands:run.embeddings.map((values,i)=>({id:`layer-${i}`,label:`Layer ${i} × ${Number(run.combineWeights[i].toFixed(3))}`,values,cells:[{row:target,column:feature}]})),transfers:[]};
  if(phase==='transform')return {...base,output:{values:layer.transformed,row:target,column:feature,published:true},operands:[{id:'aggregate',label:'Neighbor sum',values:layer.aggregated,cells:layer.aggregated[target].map((_,column)=>({row:target,column}))},{id:'parameter',label:'Example W',values:run.weightMatrix,cells:run.weightMatrix.map((_,row)=>({row,column:feature})),parameter:true}],transfers:[]};
  if(phase==='activate')return {...base,output:{values:layer.output,row:target,column:feature,published:true},operands:[{id:'before-relu',label:'Before ReLU',values:layer.transformed,cells:[{row:target,column:feature}]}],transfers:[]};
  return {...base,output:{values:phase==='commit'?layer.output:layer.aggregated,row:target,column:feature,published:phase!=='message'},
    operands:[{id:'features',label:`Layer ${frame.layer-1} features`,values:layer.input,cells:incoming.map(message=>({row:message.sourceIndex,column:feature}))},{id:'adjacency',label:'Normalized adjacency Â',values:run.normalizedAdjacency,cells:incoming.map(message=>({row:target,column:message.sourceIndex}))}],
    transfers:phase==='message'?incoming.flatMap((message,i)=>[{operandId:'features',row:message.sourceIndex,column:feature,label:`${Number(message.weight.toFixed(3))} × ${Number(message.input[feature].toFixed(3))}`,start:i/incoming.length,end:(i+1)/incoming.length},{operandId:'adjacency',row:target,column:message.sourceIndex,label:String(Number(message.weight.toFixed(3))),start:i/incoming.length,end:(i+1)/incoming.length}]):[]};
}
