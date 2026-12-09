import sys, glob, re, subprocess, os, json
url = sys.argv[1]
os.makedirs("yt_out", exist_ok=True)
r = subprocess.run(["yt-dlp","--skip-download","--write-subs","--write-auto-subs","--sub-langs","ar.*,en.*","--sub-format","vtt","--print","TITLE: %(title)s | CHANNEL: %(channel)s | DUR: %(duration_string)s | DATE: %(upload_date)s","-o","yt_out/v.%(ext)s",url],capture_output=True,text=True)
print(r.stdout); print(r.stderr[-1500:])
for f in sorted(glob.glob("yt_out/*.vtt")):
    print("=== FILE", f)
    last=None; out=[]
    for ln in open(f,encoding="utf-8"):
        ln=ln.strip()
        if not ln or ln.startswith(("WEBVTT","Kind:","Language:","NOTE")) or "-->" in ln: continue
        ln=re.sub(r"<[^>]+>","",ln)
        if ln!=last: out.append(ln); last=ln
    print("\n".join(out))
