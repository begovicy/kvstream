// Single-head FP32 attention experiment, bounded to a 64-wide head.
export const D=64;
export function fixture(n,seed=2026) {
  if(!Number.isInteger(n)||n<1||n>65536) throw Error("Context must be 1–65536.");
  let x=seed>>>0;
  function random(){ x=(Math.imul(1664525,x)+1013904223)>>>0; return (x/4294967296)*2-1; }
  const q=Float32Array.from({length:D},random), k=Float32Array.from({length:n*D},random),v=Float32Array.from({length:n*D},random);
  return {n,q,k,v};
}
export function reference({n,q,k,v}){
  const scores=new Float64Array(n), out=new Float64Array(D);
  let max=-Infinity;
  for(let i=0;i<n;i++){let s=0;for(let j=0;j<D;j++)s+=q[j]*k[i*D+j];s*=0.125;scores[i]=s;max=Math.max(max,s);}
  let sum=0;
  for(let i=0;i<n;i++){const w=Math.exp(scores[i]-max);sum+=w;for(let j=0;j<D;j++)out[j]+=w*v[i*D+j];}
  return Array.from(out,x=>x/sum);
}
export async function engine(){
  if(!navigator.gpu)throw Error("WebGPU unavailable in this browser/context.");
  const adapter=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});
  if(!adapter)throw Error("No WebGPU adapter.");
  const device=await adapter.requestDevice();
  let errors=[];
  device.addEventListener("uncapturederror",e=>errors.push(e.error.message));
  let lost=null;device.lost.then(info=>{lost=info.message||"Device lost";});
  const response=await fetch("./attention.wgsl");
  if(!response.ok)throw Error("Shader unavailable.");
  const shader=device.createShaderModule({code:await response.text()});
  const compilation=await shader.getCompilationInfo();
  const bad=compilation.messages.filter(m=>m.type==="error");
  if(bad.length)throw Error(bad.map(m=>m.message).join("; "));
  const tile=await device.createComputePipelineAsync({layout:"auto",compute:{module:shader,entryPoint:"tile"}});
  const merge=await device.createComputePipelineAsync({layout:"auto",compute:{module:shader,entryPoint:"merge"}});
  const info={vendor:adapter.info.vendor,architecture:adapter.info.architecture,fallback:adapter.info.isFallbackAdapter};
  function prepare({n,q,k,v}){
    if(![q,k,v].every(a=>a instanceof Float32Array)||!Number.isInteger(n)||n<1||n>65536||q.length!==64||k.length!==n*64||v.length!==n*64)throw Error("Invalid shape.");
    // Float64 host reference and FP32 shader are compared only on bounded finite inputs.
    for(const a of [q,k,v])for(const x of a)if(!Number.isFinite(x)||Math.abs(x)>1000)throw Error("Input out of bounds.");
    const buffers=[];
    function alloc(size,usage,data){
      if(size>device.limits.maxBufferSize)throw Error("Buffer limit.");
      const b=device.createBuffer({size,usage:usage|(data?GPUBufferUsage.COPY_DST:0)});buffers.push(b);
      if(data)device.queue.writeBuffer(b,0,data);
      return b;
    }
    const groups=Math.ceil(n/256), S=GPUBufferUsage.STORAGE;
    try {
      const qb=alloc(q.byteLength,S,q),kb=alloc(k.byteLength,S,k),vb=alloc(v.byteLength,S,v);
      const partial=alloc(groups*66*4,S),p=alloc(16,GPUBufferUsage.UNIFORM,new Uint32Array([n,groups,0,0]));
      const result=alloc(256,S|GPUBufferUsage.COPY_SRC),readback=alloc(256,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
      const entry=(binding,buffer)=>({binding,resource:{buffer}});
      const b1=device.createBindGroup({layout:tile.getBindGroupLayout(0),entries:[entry(0,qb),entry(1,kb),entry(2,vb),entry(3,partial),entry(4,p)]});
      const b2=device.createBindGroup({layout:merge.getBindGroupLayout(0),entries:[entry(3,partial),entry(4,p),entry(5,result)]});
      let busy=false,closed=false;
      return {partialBytes:groups*66*4,async run(){
        if(closed||busy)throw Error("Invalid runner state.");
        busy=true;
        try{
          if(lost||errors.length)throw Error(lost||errors.join("; "));
          const enc=device.createCommandEncoder();
          const pass=enc.beginComputePass();pass.setPipeline(tile);pass.setBindGroup(0,b1);pass.dispatchWorkgroups(groups);
          pass.setPipeline(merge);pass.setBindGroup(0,b2);pass.dispatchWorkgroups(1);pass.end();
          enc.copyBufferToBuffer(result,0,readback,0,256);device.queue.submit([enc.finish()]);
          await readback.mapAsync(GPUMapMode.READ);
          let out;
          try{out=Array.from(new Float32Array(readback.getMappedRange()));}finally{readback.unmap();}
          if(lost||errors.length||out.some(x=>!Number.isFinite(x)))throw Error(lost||errors.join("; ")||"Nonfinite output.");
          return out;
        }finally{busy=false;}
      },close(){if(busy)throw Error("Runner busy.");closed=true;buffers.forEach(b=>b.destroy());}};
    }catch(e){buffers.forEach(b=>b.destroy());throw e;}
  }
  return {info,prepare,close(){device.destroy();}};
}
const median=xs=>xs.slice().sort((a,b)=>a-b)[Math.floor(xs.length/2)];
export async function benchmark(gpu,n,seed=2026){
  const data=fixture(n,seed);const expected=reference(data);const runner=gpu.prepare(data);
  try{
    const first=await runner.run();
    const maxError=Math.max(...first.map((x,i)=>Math.abs(x-expected[i])));
    if(maxError>2e-5)throw Error("Numerical mismatch: "+maxError);
    const cpu=[],g=[];
    for(let i=0;i<7;i++){let t=performance.now();reference(data);cpu.push(performance.now()-t);}
    for(let i=0;i<7;i++){let t=performance.now();const out=await runner.run();g.push(performance.now()-t);
      if(Math.max(...out.map((x,j)=>Math.abs(x-expected[j])))>2e-5)throw Error("Repeated run mismatch.");}
    return {tokens:n,seed,dimension:64,jsReferenceMs:median(cpu),gpuReadbackMs:median(g),maxAbsError:maxError,partialBytes:runner.partialBytes};
  }finally{runner.close();}
}
