struct Params { n: u32, groups: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage,read> query: array<f32>;
@group(0) @binding(1) var<storage,read> keys: array<f32>;
@group(0) @binding(2) var<storage,read> values: array<f32>;
@group(0) @binding(3) var<storage,read_write> blocks: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage,read_write> result: array<f32>;
var<workgroup> weights: array<f32,256>;
var<workgroup> reduction: array<f32,64>;

@compute @workgroup_size(64)
fn tile(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let base = gid.x * 256u;
  var local_max = -3.402823e38;
  for(var i=lane; i<256u; i+=64u) {
    let row=base+i;
    var s=-3.402823e38;
    if(row<params.n) {
      s=0.0;
      for(var d=0u;d<64u;d++) { s+=query[d]*keys[row*64u+d]; }
      s*=0.125;
    }
    weights[i]=s;
    local_max=max(local_max,s);
  }
  reduction[lane]=local_max;
  workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u) {
    if(lane<stride) { reduction[lane]=max(reduction[lane],reduction[lane+stride]); }
    workgroupBarrier();
  }
  let m=reduction[0];
  workgroupBarrier();
  var local_sum=0.0;
  for(var i=lane;i<256u;i+=64u) {
    var w=0.0;
    if(base+i<params.n) { w=exp(weights[i]-m); }
    weights[i]=w;
    local_sum+=w;
  }
  reduction[lane]=local_sum;
  workgroupBarrier();
  for(var stride=32u;stride>0u;stride/=2u) {
    if(lane<stride){ reduction[lane]+=reduction[lane+stride]; }
    workgroupBarrier();
  }
  let off=gid.x*66u;
  if(lane==0u) { blocks[off]=m; blocks[off+1u]=reduction[0]; }
  var z=0.0;
  for(var i=0u;i<256u;i++) {
    if(base+i<params.n) { z+=weights[i]*values[(base+i)*64u+lane]; }
  }
  blocks[off+2u+lane]=z;
}

@compute @workgroup_size(64)
fn merge(@builtin(local_invocation_index) lane: u32) {
  var m=-3.402823e38;
  for(var i=0u;i<params.groups;i++){ m=max(m,blocks[i*66u]); }
  var l=0.0;
  var z=0.0;
  for(var i=0u;i<params.groups;i++){
    let off=i*66u;
    let factor=exp(blocks[off]-m);
    l+=factor*blocks[off+1u];
    z+=factor*blocks[off+2u+lane];
  }
  result[lane]=z/l;
}
