"""Run each recipe in a fresh interpreter. Include setup and checks in elapsed time."""
import pathlib, subprocess, re, time, sys
for page in sorted(pathlib.Path("website/recipes").glob("*.typ")):
    for lang, cmd, setup in [
        ("r", ["Rscript","-"], 'pdf(NULL);options(xtx.threads=1);cat(find.package("XtX"),"\\n",file=stderr())'),
        ("python",[sys.executable,"-"],'import XtX, sys; XtX.options(threads=1); print(XtX.__file__,file=sys.stderr)')]:
        chunks = re.findall(r"^```"+lang+r"\n(.*?)^```",page.read_text(),re.M|re.S)
        if not chunks: continue
        start=time.perf_counter()
        run=subprocess.run(cmd,input="\n".join([setup,*chunks]),text=True,cwd=page.parent,capture_output=True)
        print(page.stem,lang,round(time.perf_counter()-start,3),run.returncode,run.stderr.splitlines()[0],
              run.stderr[-350:] if run.returncode else "",flush=True)
