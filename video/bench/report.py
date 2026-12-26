"""Benchmark report: a results table (out/report.md), a contact sheet of first,
middle and last frames (out/contact.jpg), and every clip side by side at the
same height and length (out/compare.mp4)."""
import json
import os
import subprocess

from PIL import Image, ImageDraw


def _load(out, order):
    rows = []
    for n in order:
        p = os.path.join(out, n, "result.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    return rows


def _eta(r):
    """Minutes a full run would take, from the steps that did finish."""
    st = r.get("step_s") or []
    if not st:
        return None
    s = r["settings"]["steps"]
    per = sum(st[1:]) / max(len(st) - 1, 1) if len(st) > 1 else st[0]
    return round(per * s / 60, 1)


def main(out, models, order):
    rows = _load(out, order)
    lines = ["# AI video benchmark on the laptop", ""]
    if rows and rows[0].get("env"):
        e = rows[0]["env"]
        lines += [f"Machine: {e.get('gpu', 'CPU')} ({e.get('vram_total_mb', '?')} MB), "
                  f"{e.get('ram_total_mb', '?')} MB RAM, {e.get('cpu_threads')} CPU threads; "
                  f"torch {e.get('torch')}, diffusers {e.get('diffusers')}.", ""]
    lines += ["| Model | Kind | Size and length | Steps | Status | Generate (min) | Min per video second | "
              "s/step | Hours for a 3.5-min song | GPU peak (MB) | RAM peak (MB) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["settings"]
        st = r.get("step_s") or []
        per = round(sum(st[1:]) / max(len(st) - 1, 1), 1) if len(st) > 1 else (st[0] if st else "")
        gen = r.get("times_s", {}).get("generate")
        gen = round(gen / 60, 1) if gen else (f"~{_eta(r)} (est.)" if _eta(r) else "")
        # full-length estimate: denoising time per second of video (from the steady steps, so it
        # works for runs that were stopped too) x 210 s, model kept loaded between shots
        song_h = ""
        if len(st) > 1:
            per_clip_s = (sum(st[1:]) / (len(st) - 1)) * s["steps"]
            song_h = round(per_clip_s / (s["frames"] / s["fps"]) * 210 / 3600, 1)
        lines.append(
            f"| {r['model']} | {s['kind']} | {s['width']}x{s['height']}, {s['frames']} fr @ {s['fps']} fps | "
            f"{len(st)}/{s['steps']} | {r['status']} | {gen} | {r.get('minutes_per_video_second', '')} | {per} | {song_h} | "
            f"{r.get('vram_smi_peak_mb', '')} | {r.get('rss_peak_mb', '')} |")
    lines += ["", "Hours for a 3.5-min song = denoising time only, as if the whole song were generated as "
              "back-to-back clips with the model kept loaded (decode and loading add to it)."]
    for r in rows:
        if r["status"] != "ok":
            lines += ["", f"**{r['model']}**: {r['status']}: `{(r.get('error') or '')[:300]}`"]
    open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # continuation test: first clip + the clip continued from its last frame, back to back
    conts = []
    for n in order:
        a, b = os.path.join(out, n, "clip.mp4"), os.path.join(out, n + "-cont", "clip.mp4")
        if os.path.exists(a) and os.path.exists(b):
            j = os.path.join(out, n, "continued.mp4")
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", a, "-i", b, "-filter_complex",
                            "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-crf", "20",
                            "-pix_fmt", "yuv420p", j], check=False)
            conts.append(n)
    if conts:
        lines += ["", "Continuation test (second clip started from the first clip's last frame, joined at "
                  "the 5 s mark): " + ", ".join(f"{n}/continued.mp4" for n in conts)]
        open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")

    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return
    # contact sheet: one row per model, first / middle / last frame
    tw, th = 384, 216
    sheet = Image.new("RGB", (tw * 3 + 180, th * len(ok)), (16, 16, 16))
    dr = ImageDraw.Draw(sheet)
    for k, r in enumerate(ok):
        dr.text((8, k * th + 8), r["model"], fill=(230, 230, 230))
        for j, tag in enumerate(("first", "mid", "last")):
            p = os.path.join(out, r["model"], f"{tag}.jpg")
            if os.path.exists(p):
                im = Image.open(p).convert("RGB")
                im.thumbnail((tw, th))
                sheet.paste(im, (180 + j * tw, k * th))
    sheet.save(os.path.join(out, "contact.jpg"), quality=88)

    # side by side: each clip scaled to 360 px high, 5 s, labelled, in a grid of 2 columns
    ins, filt = [], []
    for k, r in enumerate(ok):
        ins += ["-i", os.path.join(out, r["model"], "clip.mp4")]
        filt.append(f"[{k}:v]fps=24,scale=-2:360,pad=640:360:(ow-iw)/2:0,trim=duration=5,setpts=PTS-STARTPTS,"
                    f"tpad=stop_mode=clone:stop_duration=5,trim=duration=5,"
                    f"drawtext=text='{r['model']}':x=10:y=10:fontcolor=white:fontsize=22:box=1:boxcolor=black@0.5[v{k}]")
    n = len(ok)
    if n == 1:
        graph = ";".join(filt) + ";[v0]copy[out]"
    else:
        cols = 2
        rows_n = (n + cols - 1) // cols
        if n % 2:
            filt.append("color=black:s=640x360:d=5:r=24[vpad]")
        names = [f"[v{k}]" for k in range(n)] + (["[vpad]"] if n % 2 else [])
        layout = "|".join(f"{(i % cols) * 640}_{(i // cols) * 360}" for i in range(cols * rows_n))
        graph = ";".join(filt) + f";{''.join(names)}xstack=inputs={cols * rows_n}:layout={layout}[out]"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *ins, "-filter_complex", graph, "-map", "[out]",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", os.path.join(out, "compare.mp4")],
                   check=False)
