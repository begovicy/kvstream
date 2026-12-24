"""Run the actual WebGPU browser UI and boundary checks on loopback."""
import functools,json,subprocess,tempfile
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass

def main():
    server=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Quiet,directory=str(ROOT/"web")))
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel="chrome",headless=True)
            page=browser.new_page(viewport={"width":1280,"height":1200},device_scale_factor=1,accept_downloads=True)
            errors=[];page.on("pageerror",lambda err:errors.append(str(err)))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.wait_for_function("!document.querySelector('#run').disabled || document.querySelector('#status').textContent.startsWith('No ')")
            report=page.evaluate("""async()=>{const {engine,benchmark}=await import('./gpu.js');const g=await engine();try{const cases=[];for(const n of [1,257,1024,8192,32768,65536]){cases.push(await benchmark(g,n,2026));}return {adapter:g.info,cases};}finally{g.close();}}""")
            print(json.dumps(report,indent=2),flush=True)
            with tempfile.TemporaryDirectory() as td:
                for i,n in enumerate([1024,8192,32768,65536]):
                    page.select_option("#tokens",str(n))
                    page.locator("#run").click()
                    page.wait_for_function("document.querySelector('#verification').textContent==='REFERENCE MATCH'",timeout=60000)
                    page.wait_for_timeout(450)
                    for j in range(8):page.screenshot(path=str(Path(td)/f"{i*8+j:04d}.png"),animations="disabled")
                page.screenshot(path=str(ROOT/"docs/gpu-workbench.png"),animations="disabled")
                with page.expect_download() as download:page.locator("#download").click()
                saved=json.loads(Path(download.value.path()).read_text())
                assert saved["tokens"]==65536 and saved["maxAbsError"]<2e-5
                page.select_option("#tokens","257")
                assert page.locator("#download").is_disabled()
                assert page.locator("#verification").inner_text()=="NO DATA"
                page.locator("#seed").fill("")
                page.locator("#run").click()
                assert page.locator("#verification").inner_text()=="FAILED"
                page.locator("#seed").fill("2026")
                page.locator("#run").click()
                page.wait_for_function("document.querySelector('#verification').textContent==='REFERENCE MATCH'")
                page.set_viewport_size({"width":390,"height":844})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                page.screenshot(path=str(ROOT/"docs/gpu-mobile.png"),full_page=True,animations="disabled")
                assert not errors,errors
                cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-framerate","8","-i",str(Path(td)/"%04d.png")]
                subprocess.run(cmd+["-vf","scale=1200:-2","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(ROOT/"docs/gpu-workbench.mp4")],check=True)
                subprocess.run(cmd+["-filter_complex","scale=960:-2,split[a][b];[a]palettegen[p];[b][p]paletteuse","-loop","0",str(ROOT/"docs/gpu-workbench.gif")],check=True)
            report.update({"schema":1,"browser":browser.version,"ui_export":True,"mobile_no_overflow":True,"page_errors":errors,"frames":32})
            (ROOT/"docs/gpu-benchmark.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            browser.close()
    finally:server.shutdown()
if __name__=="__main__":main()
