# ============================================================
# 🎭 REAL-TIME EMOTION DETECTION — VSCode Version
# Press  Q  in the OpenCV window to stop & generate report
# ============================================================
#
# SETUP (run once in your terminal):
#   pip install deepface opencv-python tf-keras matplotlib
#
# RUN:
#   python emotion_detection_vscode.py
#
# CONTROLS (click the video window first):
#   Q   — stop detection → show Page 1 → close → show Page 2
#   ESC — quit immediately (no report)
# ============================================================

import cv2
import numpy as np
import time
import os
import sys
from collections import Counter
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from deepface import DeepFace
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ── Config ────────────────────────────────────────────────
EMOTION_COLORS_BGR = {
    'angry':   (0,   0,   255),
    'disgust': (0,   200, 200),
    'fear':    (255, 0,   200),
    'happy':   (0,   220, 0  ),
    'sad':     (255, 80,  0  ),
    'surprise':(0,   165, 255),
    'neutral': (180, 180, 180),
}
EMOTION_COLORS_HEX = {
    'angry':   '#FF4444',
    'disgust': '#FFD700',
    'fear':    '#CC44FF',
    'happy':   '#44FF44',
    'sad':     '#4488FF',
    'surprise':'#FF8C00',
    'neutral': '#AAAAAA',
}
EMOJI_UNICODE = {
    'angry':   '😠',
    'disgust': '🤢',
    'fear':    '😨',
    'happy':   '😄',
    'sad':     '😢',
    'surprise':'😲',
    'neutral': '😐',
}
ALL_EMOTIONS = list(EMOJI_UNICODE.keys())

BG      = '#080810'
DARK    = '#111118'
GRID    = '#2a2a38'
ACCENT  = '#00dcdc'


# ── Frame annotation ──────────────────────────────────────
def draw_frame(frame, detections, frame_num, fps, history):
    for det in detections:
        region   = det.get('region', {})
        emotions = det.get('emotion', {})
        if not region or not emotions:
            continue
        x = int(region.get('x', 0)); y = int(region.get('y', 0))
        w = int(region.get('w', 0)); h = int(region.get('h', 0))
        if w < 5 or h < 5:
            continue
        dominant = max(emotions, key=emotions.get)
        conf     = emotions[dominant]
        color    = EMOTION_COLORS_BGR.get(dominant, (255, 255, 255))

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cs = 20
        for cx, cy in [(x,y),(x+w,y),(x,y+h),(x+w,y+h)]:
            dx = cs if cx==x else -cs; dy = cs if cy==y else -cs
            cv2.line(frame,(cx,cy),(cx+dx,cy),color,3)
            cv2.line(frame,(cx,cy),(cx,cy+dy),color,3)

        label = f"{dominant.upper()}  {conf:.1f}%"
        (lw,lh),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ly = y-12 if y>40 else y+h+lh+14
        cv2.rectangle(frame,(x,ly-lh-8),(x+lw+12,ly+6),color,-1)
        cv2.putText(frame, label,(x+5,ly),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,0),2)

        bx = x+w+12
        if bx+200 < frame.shape[1]:
            for i,(em,sc) in enumerate(sorted(emotions.items(),key=lambda a:-a[1])[:7]):
                by = y+i*23
                cv2.rectangle(frame,(bx,by),(bx+188,by+19),(30,30,30),-1)
                fill = int(sc/100*188)
                ec = EMOTION_COLORS_BGR.get(em,(200,200,200))
                cv2.rectangle(frame,(bx,by),(bx+fill,by+19),ec,-1)
                cv2.putText(frame,f"{em}: {sc:.1f}%",(bx+4,by+14),
                            cv2.FONT_HERSHEY_SIMPLEX,0.38,(255,255,255),1)

    overlay = frame.copy()
    cv2.rectangle(overlay,(5,5),(370,138),(0,0,0),-1)
    cv2.addWeighted(overlay,0.55,frame,0.45,0,frame)
    cv2.putText(frame,"REC  LIVE EMOTION AI",(14,32),
                cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,220,220),2)
    cv2.putText(frame,f"Frame: {frame_num}   FPS: {fps:.1f}",(14,58),
                cv2.FONT_HERSHEY_SIMPLEX,0.46,(200,200,200),1)
    if history:
        dom = Counter(history).most_common(1)[0][0]
        cv2.putText(frame,f"Dominant: {dom.upper()}  ({len(history)} detections)",
                    (14,82),cv2.FONT_HERSHEY_SIMPLEX,0.46,(0,255,80),1)
    cv2.putText(frame,"Q = Stop & Report  |  ESC = Quit",
                (14,110),cv2.FONT_HERSHEY_SIMPLEX,0.42,(120,120,255),1)
    return frame


# ── Shared style helpers ──────────────────────────────────
def _style_ax(ax):
    ax.set_facecolor(DARK)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    ax.tick_params(colors='white', labelsize=9)

def _header(fig, title, subtitle):
    fig.text(0.5, 0.985, title, ha='center', va='top',
             color='white', fontsize=15, fontweight='bold',
             fontfamily='monospace')
    fig.text(0.5, 0.962, subtitle, ha='center', va='top',
             color='#aaaacc', fontsize=9)


# ══════════════════════════════════════════════════════════
# PAGE 1 — Pie  ·  Horizontal Bar  ·  Scatter Timeline
# ══════════════════════════════════════════════════════════
def _page1(counts, total, dominant, emotion_timeline,
           session_secs, fps_log):

    fig = plt.figure(figsize=(22, 10), facecolor=BG)
    fig.canvas.manager.set_window_title('Report — Page 1 of 2  (close to see Page 2)')

    subtitle = (f"Duration: {session_secs:.0f}s  |  "
                f"Frames: {len(fps_log)}  |  "
                f"Detections: {total}  |  "
                f"Dominant: {EMOJI_UNICODE.get(dominant,'')} {dominant.upper()}  "
                f"  [ close this window → Page 2 ]")
    _header(fig, '🎭  Emotion Detection — Page 1 / 2', subtitle)

    gs = gridspec.GridSpec(1, 3, figure=fig,
                           left=0.04, right=0.98,
                           top=0.88, bottom=0.09,
                           wspace=0.38)

    ax_pie  = fig.add_subplot(gs[0, 0])
    ax_bar  = fig.add_subplot(gs[0, 1])
    ax_tl   = fig.add_subplot(gs[0, 2])

    # ── ① Clean Donut Pie ─────────────────────────────────
    # Sort by count so slices are ordered largest→smallest
    sorted_items = counts.most_common()
    labels_raw   = [e for e, _ in sorted_items]
    sizes        = [counts[e] for e in labels_raw]
    colors_pie   = [EMOTION_COLORS_HEX.get(e, '#888') for e in labels_raw]

    ax_pie.set_facecolor(BG)

    wedges, _, autotexts = ax_pie.pie(
        sizes,
        colors=colors_pie,
        autopct=lambda p: f'{p:.1f}%' if p >= 3 else '',   # hide tiny labels
        pctdistance=0.72,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=3),
        textprops={'fontsize': 0},    # hide outer labels (we use legend instead)
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color('white')
        at.set_fontweight('bold')

    # Centre badge
    pct_dom = counts[dominant] / total * 100
    ax_pie.text(0,  0.10, EMOJI_UNICODE.get(dominant, ''),
                ha='center', va='center', fontsize=26)
    ax_pie.text(0, -0.18, dominant.upper(),
                ha='center', va='center', color='white',
                fontsize=11, fontweight='bold', fontfamily='monospace')
    ax_pie.text(0, -0.38, f'{pct_dom:.1f}%',
                ha='center', va='center', color=EMOTION_COLORS_HEX.get(dominant,'white'),
                fontsize=10, fontweight='bold')

    # Clean external legend — one row per emotion
    legend_patches = [
        mpatches.Patch(
            color=EMOTION_COLORS_HEX.get(e, '#888'),
            label=f"{EMOJI_UNICODE.get(e,'')}  {e.capitalize():<9}  "
                  f"{counts[e]/total*100:5.1f}%  ({counts[e]} detections)"
        )
        for e, _ in sorted_items
    ]
    ax_pie.legend(
        handles=legend_patches,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.30),
        ncol=2,
        fontsize=9,
        facecolor='#1a1a2a',
        labelcolor='white',
        framealpha=0.85,
        edgecolor=GRID,
        handlelength=1.4,
        handleheight=1.1,
        borderpad=0.8,
        labelspacing=0.55,
    )
    ax_pie.set_title('① Emotion Share', color='white', fontsize=13,
                     fontweight='bold', pad=14)

    # ── ② Horizontal bar ──────────────────────────────────
    _style_ax(ax_bar)
    ems_s  = [e for e, _ in counts.most_common()]
    vals_s = [counts[e]/total*100 for e in ems_s]
    clrs_b = [EMOTION_COLORS_HEX.get(e,'#888') for e in ems_s]

    bars = ax_bar.barh(ems_s, vals_s, color=clrs_b,
                       edgecolor='#1a1a28', linewidth=0.8, height=0.60)
    for bar, val, em in zip(bars, vals_s, ems_s):
        ax_bar.text(bar.get_width()+0.6,
                    bar.get_y()+bar.get_height()/2,
                    f'{val:.1f}%', va='center', color='white', fontsize=10,
                    fontweight='bold')
        ax_bar.text(-1.2, bar.get_y()+bar.get_height()/2,
                    EMOJI_UNICODE.get(em,''), va='center', ha='right',
                    fontsize=13)

    # Count labels inside bars
    for bar, val, em in zip(bars, vals_s, ems_s):
        if val > 6:
            ax_bar.text(bar.get_width()/2,
                        bar.get_y()+bar.get_height()/2,
                        f'{counts[em]}', va='center', ha='center',
                        color='black', fontsize=8, fontweight='bold', alpha=0.7)

    ax_bar.set_xlabel('Percentage  (%)', color='#aaa', fontsize=10)
    ax_bar.set_title('② Ranked Breakdown', color='white', fontsize=13,
                     fontweight='bold', pad=10)
    ax_bar.set_xlim(-2.5, max(vals_s)+16)
    ax_bar.xaxis.grid(True, color=GRID, linewidth=0.5, linestyle='--')
    ax_bar.set_axisbelow(True)
    ax_bar.tick_params(axis='y', labelsize=10, labelcolor='white')
    ax_bar.set_yticklabels([e.capitalize() for e in ems_s])

    # ── ③ Scatter timeline ────────────────────────────────
    _style_ax(ax_tl)
    ys = [ALL_EMOTIONS.index(e) if e in ALL_EMOTIONS else 0
          for e in emotion_timeline]
    xs = list(range(len(ys)))
    if xs:
        tl_colors = [EMOTION_COLORS_HEX.get(e,'#888') for e in emotion_timeline]
        ax_tl.plot(xs, ys, color='#2a2a40', linewidth=0.5, zorder=1)
        ax_tl.scatter(xs, ys, c=tl_colors, s=22, zorder=2, alpha=0.88)

    ax_tl.set_yticks(range(len(ALL_EMOTIONS)))
    ax_tl.set_yticklabels(
        [f"{EMOJI_UNICODE[e]} {e}" for e in ALL_EMOTIONS],
        color='white', fontsize=9)
    ax_tl.set_xlabel('Detection #', color='#aaa', fontsize=10)
    ax_tl.set_title('③ Emotion Timeline', color='white', fontsize=13,
                    fontweight='bold', pad=10)
    ax_tl.yaxis.grid(True, color=GRID, linewidth=0.4, linestyle='--')
    ax_tl.set_axisbelow(True)

    plt.savefig(f"emotion_page1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                dpi=130, facecolor=BG, bbox_inches='tight')
    return fig


# ══════════════════════════════════════════════════════════
# PAGE 2 — Rolling Trend  ·  Heatmap
# ══════════════════════════════════════════════════════════
def _page2(counts, total, dominant, emotion_timeline,
           session_secs, fps_log):

    avg_fps = sum(fps_log)/len(fps_log) if fps_log else 0
    fig = plt.figure(figsize=(22, 9), facecolor=BG)
    fig.canvas.manager.set_window_title('Report — Page 2 of 2')

    subtitle = (f"Duration: {session_secs:.0f}s  |  "
                f"Avg FPS: {avg_fps:.1f}  |  "
                f"Detections: {total}")
    _header(fig, '🎭  Emotion Detection — Page 2 / 2', subtitle)

    gs = gridspec.GridSpec(1, 3, figure=fig,
                           left=0.05, right=0.97,
                           top=0.88, bottom=0.11,
                           wspace=0.35)

    ax_roll   = fig.add_subplot(gs[0, :2])
    ax_heat   = fig.add_subplot(gs[0, 2])

    window = max(1, total // 20)

    # ── ④ Rolling area ────────────────────────────────────
    _style_ax(ax_roll)
    for em in ALL_EMOTIONS:
        binary = [1 if e==em else 0 for e in emotion_timeline]
        if sum(binary) == 0:
            continue
        rolled = [
            sum(binary[max(0,i-window):i+1])/(window+1)*100
            for i in range(len(binary))
        ]
        hx = EMOTION_COLORS_HEX.get(em,'#888')
        ax_roll.plot(rolled,
                     label=f"{EMOJI_UNICODE[em]} {em}",
                     color=hx, linewidth=2.0, alpha=0.95)
        ax_roll.fill_between(range(len(rolled)), rolled,
                             alpha=0.12, color=hx)

    ax_roll.set_xlabel('Detection #', color='#aaa', fontsize=10)
    ax_roll.set_ylabel('Rolling  %', color='#aaa', fontsize=10)
    ax_roll.set_title(f'④ Rolling Emotion Trend   (window = {window} detections)',
                      color='white', fontsize=13, fontweight='bold', pad=10)
    ax_roll.legend(loc='upper right', fontsize=9,
                   facecolor='#1a1a28', labelcolor='white',
                   framealpha=0.80, ncol=4, edgecolor=GRID)
    ax_roll.yaxis.grid(True, color=GRID, linewidth=0.4, linestyle='--')
    ax_roll.xaxis.grid(True, color=GRID, linewidth=0.3, linestyle=':')
    ax_roll.set_axisbelow(True)

    # ── ⑤ Heatmap ─────────────────────────────────────────
    _style_ax(ax_heat)
    vals_sorted = [counts.get(e,0)/total*100 for e in ALL_EMOTIONS]
    heat_vals   = np.array([[v] for v in vals_sorted])

    im = ax_heat.imshow(heat_vals, aspect='auto', cmap='plasma',
                        vmin=0, vmax=max(vals_sorted) if vals_sorted else 1)

    ax_heat.set_yticks(range(len(ALL_EMOTIONS)))
    ax_heat.set_yticklabels(
        [f"{EMOJI_UNICODE[e]}  {e.capitalize()}" for e in ALL_EMOTIONS],
        color='white', fontsize=10)
    ax_heat.set_xticks([])
    ax_heat.set_title('⑤ Intensity Heatmap', color='white', fontsize=13,
                      fontweight='bold', pad=10)

    for i, e in enumerate(ALL_EMOTIONS):
        val = counts.get(e,0)/total*100
        cnt = counts.get(e,0)
        # percentage
        ax_heat.text(0, i, f'{val:.1f}%',
                     ha='center', va='center',
                     color='white', fontsize=11, fontweight='bold')
        # count in small text below
        ax_heat.text(0, i+0.30, f'({cnt} detections)',
                     ha='center', va='center',
                     color='#cccccc', fontsize=7.5)

    cbar = plt.colorbar(im, ax=ax_heat, fraction=0.06, pad=0.04)
    cbar.set_label('% of detections', color='#aaa', fontsize=9)
    cbar.ax.yaxis.set_tick_params(color='white', labelcolor='white')

    plt.savefig(f"emotion_page2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                dpi=130, facecolor=BG, bbox_inches='tight')
    return fig


# ── Report orchestrator ───────────────────────────────────
def show_final_report(history, emotion_timeline, fps_log, session_secs):
    if not history:
        print("\n⚠️  No emotion data collected.")
        return

    counts   = Counter(history)
    total    = len(history)
    dominant = counts.most_common(1)[0][0]
    avg_fps  = sum(fps_log)/len(fps_log) if fps_log else 0

    # Terminal summary
    print("\n" + "═"*60)
    print("   📊  SESSION EMOTION REPORT")
    print("═"*60)
    print(f"   Duration         : {session_secs:.1f} s")
    print(f"   Total Frames     : {len(fps_log)}")
    print(f"   Total Detections : {total}")
    print(f"   Avg FPS          : {avg_fps:.1f}")
    print(f"   Dominant Emotion : {EMOJI_UNICODE.get(dominant,'')} {dominant.upper()}")
    print()
    for em, cnt in counts.most_common():
        pct = cnt/total*100
        bar = '█'*int(pct/2)
        print(f"   {EMOJI_UNICODE.get(em,'')} {em:10s} {bar:<26} {pct:.1f}%")
    print("═"*60)
    print("\n📊 Page 1 opening — Pie · Bar · Timeline")
    print("   Close Page 1 window → Page 2 opens automatically\n")

    fig1 = _page1(counts, total, dominant, emotion_timeline,
                  session_secs, fps_log)
    plt.figure(fig1.number)
    plt.show(block=True)       # wait until user closes Page 1

    print("📊 Page 2 opening — Rolling Trend · Heatmap\n")
    fig2 = _page2(counts, total, dominant, emotion_timeline,
                  session_secs, fps_log)
    plt.figure(fig2.number)
    plt.show(block=True)


# ── MAIN ──────────────────────────────────────────────────
def run_realtime(camera_index: int = 0, process_every: int = 2):
    print("="*60)
    print("  🎭  REAL-TIME EMOTION DETECTION  —  VSCode")
    print("="*60)
    print(f"  Camera        : {camera_index}")
    print(f"  Process every : {process_every} frame(s)")
    print()
    print("  Controls (click the video window first):")
    print("    Q   → Stop & generate 2-page report")
    print("    ESC → Quit without report")
    print("="*60)
    print("\n  Opening camera…")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"\n❌  Cannot open camera {camera_index}.")
        print("    Try camera_index=1 or 2.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Resolution    : {w}×{h}")
    print("\n  ✅  Camera ready — video window opening now…\n")

    history          = []
    emotion_timeline = []
    fps_log          = []
    frame_num        = 0
    last_detections  = []
    start_time       = time.time()
    last_time        = start_time
    generate_report  = False

    WIN = "🎭 Emotion AI  |  Q = Stop & Report  |  ESC = Quit"

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            frame_num += 1

            if frame_num % process_every == 0:
                try:
                    results = DeepFace.analyze(
                        frame,
                        actions=['emotion'],
                        enforce_detection=False,
                        detector_backend='opencv',
                        silent=True,
                    )
                    last_detections = (
                        results if isinstance(results, list) else [results]
                    )
                    for det in last_detections:
                        emo = det.get('emotion', {})
                        if emo:
                            dom = max(emo, key=emo.get)
                            history.append(dom)
                            emotion_timeline.append(dom)
                except Exception:
                    pass

            now      = time.time()
            elapsed  = now - last_time
            fps      = 1.0/elapsed if elapsed > 0 else 0.0
            fps_log.append(fps)
            last_time = now

            annotated = draw_frame(frame.copy(), last_detections,
                                   frame_num, fps, history)
            cv2.imshow(WIN, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                print("\n🛑  Q pressed — stopping…")
                generate_report = True
                break
            if key == 27:
                print("\n⏹  ESC pressed — quitting.")
                break

    except KeyboardInterrupt:
        print("\n⏹  Ctrl+C.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

        session_secs = time.time() - start_time
        avg = sum(fps_log)/len(fps_log) if fps_log else 0
        print(f"\n⏱  {session_secs:.1f}s  |  {frame_num} frames  "
              f"|  {len(history)} detections  |  {avg:.1f} FPS avg")

        if generate_report:
            show_final_report(history, emotion_timeline, fps_log, session_secs)
        else:
            print("ℹ️   No report (press Q next time).")


if __name__ == '__main__':
    run_realtime(
        camera_index=0,   # change to 1 or 2 if webcam not detected
        process_every=2,  # frames between DeepFace runs
    )
