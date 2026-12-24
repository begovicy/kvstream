"""Generate the visual benchmark from the actual recorded CSV."""
import csv,statistics,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
with (ROOT/"docs/benchmark.csv").open() as f:
    rows=list(csv.DictReader(f))
contexts=sorted({int(r["tokens"]) for r in rows})
def med(n,k):return statistics.median(float(r[k]) for r in rows if int(r["tokens"])==n)
def font(n,b=False):
    for p in (Path("C:/Windows/Fonts/"+("segoeuib.ttf" if b else "segoeui.ttf")),Path("/usr/share/fonts/truetype/dejavu/"+("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"))):
        if p.exists():return ImageFont.truetype(str(p),n)
    return ImageFont.load_default()
def frame(n):
    im=Image.new("RGB",(1440,900),"#101923");g=ImageDraw.Draw(im)
    def tx(x,y,s,size=22,color="#e9f1f5",bold=False):g.text((x,y),str(s),font=font(size,bold),fill=color)
    tx(40,24,"KVSTREAM / INFERENCE SYSTEMS RESEARCH",18,"#7ed9c7",True)
    tx(40,63,"Memory is a design constraint.",49,bold=True)
    tx(40,132,f"{n:,} tokens / dimension 64 / three seeds / CPU release build",24,"#aec1cc")
    for l,title in [(40,"KV storage payload"),(740,"Median latency per query")]:
        g.rectangle((l,200,l+660,694),fill="#162936",outline="#38505c")
        tx(l+24,222,title,27,bold=True)
    for i,(name,key,col) in enumerate([("Dense FP32","dense_bytes","#a2b4c1"),("Rowwise INT8","int8_bytes","#70d9c1")]):
        v=med(n,key);y=310+130*i
        tx(65,y,name,22,col,True);tx(480,y,f"{v/1048576:.3g} MiB",24,col,True)
        g.rectangle((65,y+42,675,y+63),fill="#304754")
        g.rectangle((65,y+42,65+610*v/med(n,"dense_bytes"),y+63),fill=col)
    tx(65,590,f"Payload reduction: {1-med(n,'int8_bytes')/med(n,'dense_bytes'):.2%}",24,"#70d9c1",True)
    maximum=max(med(n,k) for k in ("reference_ms","stream_ms","int8_ms"))
    for i,(name,key,col) in enumerate([("Reference","reference_ms","#a2b4c1"),("Dense streaming","stream_ms","#81b0e7"),("INT8 streaming","int8_ms","#70d9c1")]):
        y=290+118*i;v=med(n,key)
        tx(765,y,name,22,col,True);tx(1180,y,f"{v:.3f} ms",23,col,True)
        g.rectangle((765,y+41,1375,y+63),fill="#304754")
        g.rectangle((765,y+41,765+610*v/maximum,y+63),fill=col)
    tx(40,730,f"Auxiliary vectors: {med(n,'reference_aux_payload_bytes')/1024:.1f} KiB reference vs 1 KiB streaming",25,bold=True)
    tx(40,780,"Memory reduction is exact payload accounting; latency is measured, not simulated.",22,"#aec1cc")
    tx(40,840,"Synthetic inputs. No GPU, trained-model accuracy, RSS, or end-to-end speed claim.",18,"#aec1cc")
    return im
with TemporaryDirectory() as td:
    for i,n in enumerate(contexts):
        im=frame(n)
        for j in range(12):im.save(Path(td)/f"{i*12+j:04d}.png")
    frame(contexts[-1]).save(ROOT/"docs/benchmark.png")
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-framerate","8","-i",str(Path(td)/"%04d.png")]
    subprocess.run(cmd+["-vf","scale=1200:-2","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(ROOT/"docs/benchmark.mp4")],check=True)
    subprocess.run(cmd+["-filter_complex","scale=960:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse","-loop","0",str(ROOT/"docs/benchmark.gif")],check=True)
print("Rendered 48 frames from recorded CPU benchmark")
