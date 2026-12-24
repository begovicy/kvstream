import {engine,benchmark} from "./gpu.js";
const $=id=>document.getElementById(id);
let gpu=null,last=null;
$("run").disabled=true;
try{gpu=await engine();$("adapter").textContent=[gpu.info.vendor||"unknown vendor",gpu.info.architecture||"unknown architecture",gpu.info.fallback?"fallback adapter":"non-fallback adapter"].join(" / ");$("status").textContent="Ready. Run a bounded numerical experiment.";$("run").disabled=false;}catch(e){$("status").textContent=e.message;}
$("run").addEventListener("click",async()=>{
  $("run").disabled=true;$("tokens").disabled=true;$("seed").disabled=true;$("download").disabled=true;$("status").textContent="Running reference and GPU validation…";$("verification").textContent="RUNNING";last=null;
  for(const id of ["cpu","gpu","error","memory","cpuLabel","gpuLabel"])$(id).textContent="—";
  $("cpuBar").style.width="0";$("gpuBar").style.width="0";
  try{
    const seed=Number($("seed").value);
    if(!$("seed").value.trim()||!Number.isInteger(seed)||seed<0||seed>4294967295)throw Error("Seed must be an unsigned 32-bit integer.");
    const result=await benchmark(gpu,Number($("tokens").value),seed);
    last={schema:1,adapter:gpu.info,...result};
    $("cpu").textContent=result.jsReferenceMs.toFixed(3)+" ms";$("gpu").textContent=result.gpuReadbackMs.toFixed(3)+" ms";
    $("error").textContent=result.maxAbsError.toExponential(2);$("memory").textContent=(result.partialBytes/1024).toFixed(2)+" KiB";
    $("cpuLabel").textContent=$("cpu").textContent;$("gpuLabel").textContent=$("gpu").textContent;
    const max=Math.max(result.jsReferenceMs,result.gpuReadbackMs,0.001);
    $("cpuBar").style.width=(100*result.jsReferenceMs/max)+"%";$("gpuBar").style.width=(100*result.gpuReadbackMs/max)+"%";
    $("verification").textContent="REFERENCE MATCH";$("status").textContent="Verified within 2e-5 absolute error.";$("download").disabled=false;
  }catch(e){$("verification").textContent="FAILED";$("status").textContent=e.message;}finally{$("run").disabled=false;$("tokens").disabled=false;$("seed").disabled=false;}
});
$("download").addEventListener("click",()=>{if(!last)return;const u=URL.createObjectURL(new Blob([JSON.stringify(last,null,2)+"\n"],{type:"application/json"}));const a=document.createElement("a");a.href=u;a.download="kvstream-gpu-"+last.tokens+".json";a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);});

for(const id of ["tokens","seed"])$(id).addEventListener("input",()=>{
  if(!gpu)return;
  last=null;$("download").disabled=true;$("verification").textContent="NO DATA";
  $("status").textContent="Settings changed. Run again to measure.";
  for(const key of ["cpu","gpu","error","memory","cpuLabel","gpuLabel"])$(key).textContent="?";
  $("cpuBar").style.width="0";$("gpuBar").style.width="0";
});
