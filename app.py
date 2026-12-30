"""Windows 11 desktop prototype. No server, API key, or external upload."""
import csv
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import re
import threading
import tempfile
import time
# The BAT launcher imports this module before creating the first Tk window.
# System DPI awareness keeps Tk 8.6 at the primary display's native density.
if os.name == "nt":
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import uuid
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image, ImageTk

from measurement import Settings, analyze, calibrate, channel_roi, demo_frame, polyline_length, summarize
from coin_scale import ONE_YEN_DIAMETER_MM, CoinReference, coin_pattern, find_coin_rim
from ai_measurement import AIJob, AIWorker, LiveTracker
from instance_counting import count_summary
from visible_measurement import visible_segment_count
from body_dimensions import DIMENSION_COLUMNS,dimension_record,dimension_text,populate_body_widths

BASE = Path(__file__).resolve().parent


def application_version(base=BASE):
    try:
        path=Path(base)/'update_manifest.json'
        if path.stat().st_size>1024*1024:return ''
        version=json.loads(path.read_text(encoding='utf-8')).get('version','')
        return version if isinstance(version,str) and re.fullmatch(r'[A-Za-z0-9._+\-]{1,64}',version) else ''
    except (OSError,ValueError,AttributeError):return ''


def open_camera_stream(index, backend):
    """Keep the first working stream and its actual first frame."""
    for mode in ((1920, 1080), (1280, 720), None):
        cap = None
        try:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                if mode:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, mode[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, mode[1])
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    return cap, frame
        except cv2.error:
            pass
        if cap is not None:
            cap.release()
    return None, None


class Capture:
    """Keep only the latest frame; avoid a growing video latency buffer."""
    def __init__(self, source, camera=False):
        self.source, self.camera = source, camera
        self.frames = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.terminal = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        cap = None
        try:
            backend = cv2.CAP_DSHOW if self.camera and os.name == "nt" else cv2.CAP_ANY
            first = None
            if self.camera:
                cap, first = open_camera_stream(self.source, backend)
            else:
                cap = cv2.VideoCapture(self.source, backend)
            if cap is None or not cap.isOpened():
                self.terminal = "映像を開けません。カメラ番号・OBSの使用状況を確認してください。"
                return
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 1 <= fps <= 120 else 30
            due = time.monotonic()
            while not self.stop.is_set():
                if self.pause.is_set() and not self.camera:
                    self.stop.wait(0.03)
                    due = time.monotonic()
                    continue
                if first is not None:
                    ok, frame, first = True, first, None
                else:
                    ok, frame = cap.read()
                if not ok:
                    self.terminal = "映像が途切れました。再接続してください。" if self.camera else "録画の終端です。"
                    break
                position = None if self.camera else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not self.pause.is_set():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                    self.frames.put_nowait((frame, position, time.monotonic()))
                due += 1 / fps
                self.stop.wait(max(0, due - time.monotonic()))
                due = max(due, time.monotonic() - 1 / fps)
        except Exception as exc:
            self.terminal = f"映像の取得エラー: {exc}"
        finally:
            if cap is not None:
                cap.release()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=0.5)


class App:
    def __init__(self, root):
        self.root = root
        self.app_version=application_version()
        root.title("蚕CHANNEL 頭数・体長チェック — " + ("学校用・" if os.environ.get('KAIKO_SCHOOL_MODE') == '1' else '') + "1〜5齢 自動解析・試験版" + (" / "+self.app_version if self.app_version else ''))
        self.density = max(1.0, root.winfo_fpixels("1i") / 96)
        width = min(round(1320*self.density), root.winfo_screenwidth()-48)
        height = min(round(840*self.density), root.winfo_screenheight()-round(110*self.density))
        root.geometry(f"{width}x{height}")
        root.minsize(720, 480)
        self.capture = None
        self.frame = None
        self.source = "デモ（合成画像）"
        self.position = None
        self.ppmm = None
        self.calibration_points = []
        self.calibration_coin = None
        self.coin_reference = None
        self.coin_preview = None
        self.roi = None
        self.mode = "auto"
        self.points = []
        self.paused = False
        self.ended = False
        self.candidates = []
        self.mask = None
        self.settings = Settings()
        self.last_analysis = 0
        self.latest_acquired = None
        self.display_scale = 1.0
        storage_root = os.environ.get("KAIKO_STORAGE_ROOT")
        self.data = (Path(storage_root) if storage_root else BASE) / "data"
        self.data.mkdir(parents=True, exist_ok=True)
        self.obs_path = self.data / "obs_status.txt"
        self.csv_path = self.data / "measurements.csv"
        self.io_error = ""
        self.ai_worker = None
        self.ai_mode = "off"
        self.ai_failed = False
        self.ai_pending = False
        self.new_series()
        self.build_ui()
        self.set_static(demo_frame(), self.source)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(50, self.tick)
        if (storage_root and os.environ.get('KAIKO_ONE_CLICK') == '1'
                and BASE == Path(storage_root) / '_internal' and os.environ.get('KAIKO_VENV_PATH')
                and (BASE / 'beta_updates.py').is_file()):
            from beta_updates import cleanup_after_launch
            worker = threading.Thread(target=cleanup_after_launch,
                                      args=(storage_root, os.environ['KAIKO_VENV_PATH']), daemon=True)
            root.after(2500, worker.start)
        archive_config=self.data/'archive_batch/config.json'
        try:
            if archive_config.is_file() and json.loads(archive_config.read_text(encoding='utf-8')).get('auto_start'):
                root.after(1000,self.start_archive_batch)
        except (OSError,ValueError):pass

    def new_series(self):
        # Scale changes start a new statistics series, but not new animal IDs.
        if not hasattr(self, 'tracker'):
            self.tracker = LiveTracker()
        self.series = uuid.uuid4().hex[:12]
        self.adaptive_tiles = False
        self.ai_generation = getattr(self, "ai_generation", 0) + 1
        self.history = []
        self.last_log = -1e20
        self.last_model_info = {}
        self.prompt_labels = []
        self.prompt_candidates = []
        self.prompt_selected = None
        self.prompt_saved = False

    def build_ui(self):
        self.compact_toolbar = top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        self.camera_index = tk.StringVar(value="0")
        self.known = tk.StringVar(value="10")
        self.save_directory = tk.StringVar(value=str(self.data.resolve()))
        self.show_mask = tk.BooleanVar()
        self.show_uncertain = tk.BooleanVar(value=False)
        for title, action in (("画像／録画を開く", self.open_file),
                              ("カメラ接続", self.open_camera),
                              ("一時停止／再生", self.toggle_pause),
                              ("1円玉で校正", lambda: self.begin("coin"))):
            ttk.Button(top, text=title, width=-1, command=action).pack(side="left", padx=2)
        more = ttk.Menubutton(top, text="その他", width=-1)
        more.pack(side="right", padx=2)
        buttons = top.winfo_children()[:-1]
        titles = [b.cget("text") for b in buttons]
        full_width = sum(b.winfo_reqwidth() for b in top.winfo_children()) + 40

        def fit_toolbar(event):
            labels = titles if event.width >= full_width else ("開く", "カメラ", "停止／再生", "1円玉")
            for button, title in zip(buttons, labels):
                if button.cget("text") != title:
                    button.configure(text=title)

        top.bind("<Configure>", fit_toolbar)
        menu = tk.Menu(more, tearoff=False)
        more.configure(menu=menu)
        settings = tk.Toplevel(self.root)
        settings.withdraw()
        settings.title("設定")
        settings.protocol("WM_DELETE_WINDOW", settings.withdraw)
        settings.bind("<Escape>", lambda event: settings.withdraw())

        def open_settings():
            settings.deiconify()
            settings.lift()

        menu.add_command(label="設定（カメラ番号・解析方式）", command=open_settings)
        section = tk.Menu(menu, tearoff=False)
        menu.add_cascade(label="基準・測定範囲", menu=section)
        def set_reference():
            from tkinter.simpledialog import askfloat
            mm = askfloat("基準線", "基準線の長さ（mm）", initialvalue=float(self.known.get()),
                          minvalue=0.001, parent=self.root)
            if mm is not None:
                self.known.set(str(mm))
                self.begin("calibrate")

        section.add_command(label="基準線を2点指定", command=set_reference)
        section.add_command(label="基準を解除（px）", command=self.clear_scale)
        section.add_command(label="測定範囲を2点指定", command=lambda: self.begin("roi"))
        section.add_command(label="範囲を全体に戻す", command=self.clear_roi)
        section.add_command(label="主映像：左77%", command=self.use_channel_layout)
        section.add_command(label="主映像：左2/3", command=lambda: self.use_channel_layout("two_thirds"))
        section = tk.Menu(menu, tearoff=False)
        menu.add_cascade(label="手動測定", menu=section)
        section.add_command(label="手動で体長をなぞる", command=lambda: self.begin("manual"))
        section.add_command(label="手動測定を確定・保存", command=self.finish_manual)
        section.add_command(label="1点戻す", command=self.undo)
        section = tk.Menu(menu, tearoff=False)
        menu.add_cascade(label="解析・拾い直し", menu=section)
        section.add_command(label="AIでこの画面を解析", command=self.start_ai_once)
        section.add_command(label="小さい蚕を細かく探索（試験）", command=self.start_ai_fine)
        section.add_command(label="縮小画像を再探索", command=lambda: self.start_ai_once(adaptive=True))
        section.add_command(label="AIで映像を繰り返し解析", command=self.start_ai_live)
        section.add_command(label="色と形の抽出に戻る", command=self.stop_ai)
        section.add_command(label="蚕をクリックして拾い直す", command=lambda: self.begin("ai_point"))
        section.add_command(label="指定した点で再検出", command=self.request_prompt)
        section.add_command(label="全身を確認して保存", command=self.finish_prompt)
        section = tk.Menu(menu, tearoff=False)
        menu.add_cascade(label="保存", menu=section)
        section.add_command(label="検証用ZIPを保存", command=self.save_sample)
        section.add_command(label="ZIP保存先を開く", command=self.open_samples)
        section.add_command(label="保存先を開く", command=self.open_data)
        section.add_command(label="パスをコピー", command=self.copy_data_path)
        section = tk.Menu(menu, tearoff=False)
        menu.add_cascade(label="改善・収集", menu=section)
        section.add_command(label="改善モード", command=self.start_improvement)
        section.add_command(label="改善用ZIPを作る", command=self.start_review_export)
        section.add_command(label="アーカイブを自動収集・解析", command=self.start_archive_batch)
        menu.add_command(label="デモ", command=lambda: self.set_static(demo_frame(), "デモ（合成画像）"))
        tabs = ttk.Notebook(settings)
        tabs.pack(fill="both", expand=True, padx=10, pady=10)
        engines = ttk.Frame(tabs, padding=10)
        tabs.add(engines, text="基本")
        ttk.Label(engines, text="カメラ番号").pack(anchor="w")
        ttk.Entry(engines, textvariable=self.camera_index, width=5).pack(anchor="w")
        ttk.Label(engines, text="解析方式").pack(anchor="w", pady=(8, 0))
        self.ai_engine_choice = tk.StringVar(value="自動計測（1〜5齢）")
        engine_menu = ttk.Combobox(engines, textvariable=self.ai_engine_choice,
                                  values=(["自動計測（1〜5齢）", "自作モデル（試験）", "自作輪郭（比較）", "自作輪郭（以前のv6）", "色と形（試験）"] + ([] if os.environ.get("KAIKO_ONE_CLICK") == "1" else ["MobileSAM（従来）"])), state="readonly", width=24)
        engine_menu.pack(anchor="w")
        engine_menu.bind("<<ComboboxSelected>>", self.change_ai_engine)
        ttk.Checkbutton(engines, text="要確認の候補（？・灰色）を表示", variable=self.show_uncertain,
                        command=self.render).pack(anchor="w", pady=8)
        ttk.Label(engines, text="保存先").pack(anchor="w")
        ttk.Entry(engines, textvariable=self.save_directory, state="readonly", width=32).pack(fill="x")
        params = ttk.Frame(tabs, padding=10)
        tabs.add(params, text="色と形（試験）")
        self.appearance = tk.StringVar(value="明るい蚕")
        ttk.Combobox(params, textvariable=self.appearance, values=["明るい蚕", "暗い蚕"],
                     state="readonly", width=12).grid(row=0, columnspan=2)
        self.params = {}
        for label, key in [("明るさ境界", "brightness"), ("彩度上限", "saturation"),
                           ("面積最小px²", "min_area"), ("面積最大px²", "max_area"),
                           ("細長さ下限", "min_aspect")]:
            var = tk.StringVar(value=str(getattr(self.settings, key)))
            self.params[key] = var
            row = len(self.params)
            ttk.Label(params, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(params, textvariable=var, width=9).grid(row=row, column=1)
        ttk.Checkbutton(params, text="検出マスク表示", variable=self.show_mask,
                        command=self.render).grid(row=6, columnspan=2)
        ttk.Button(params, text="検出設定を適用", command=self.apply_settings).grid(row=7, columnspan=2)
        ttk.Button(settings, text="閉じる", command=settings.withdraw).pack(pady=(0, 8))

        self.status = tk.StringVar()
        status = ttk.Label(self.root, textvariable=self.status, padding=(8, 2), wraplength=680)
        status.pack(fill="x")
        status.bind("<Configure>", lambda e: status.configure(wraplength=max(200, e.width-24)))
        content = ttk.Frame(self.root, padding=8)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=0, minsize=300)
        content.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(content, width=1, height=1, bg="#15201d", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Button-3>", self.click)
        self.canvas.bind("<Configure>", lambda event: self.render())
        panel = ttk.Notebook(content, width=300, height=1)

        def fit_panel(event):
            target = max(300, min(round(300*self.density), int(event.width*.34)))
            if panel.winfo_pixels(panel.cget("width")) != target:
                panel.configure(width=target)

        content.bind("<Configure>", fit_panel)
        panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        side = ttk.Frame(panel, padding=4)
        chart_tab = ttk.Frame(panel, padding=4)
        self.camera_panel = panel
        self.camera_tab = ttk.Frame(panel)
        self.live_label = ttk.Label(self.camera_tab, anchor="center", text="映像待ち")
        self.live_label.pack(expand=True, fill="both")
        ttk.Label(self.camera_tab, text="水色は追跡位置、灰色は再検出待ち。左の輪郭と測定値はAI解析時点のものです。",
                  wraplength=260).pack(pady=6)
        panel.add(side, text="測定結果")
        panel.add(chart_tab, text="グラフ・凡例")
        self.result = tk.StringVar()
        summary = ttk.Label(side, textvariable=self.result, justify="left", wraplength=282)
        summary.pack(anchor="w", fill="x")
        side.bind("<Configure>", lambda event: summary.configure(wraplength=max(240, event.width-14)))
        self.resolution = tk.StringVar()
        ttk.Label(side, textvariable=self.resolution).pack(anchor="w")
        listing = ttk.LabelFrame(side, text="個体サイズ（体長×体幅）", padding=2)
        listing.pack(fill="both", expand=True, pady=4)
        self.items = tk.Listbox(listing, width=1, height=1)
        xbar = ttk.Scrollbar(listing, orient="horizontal", command=self.items.xview)
        ybar = ttk.Scrollbar(listing, command=self.items.yview)
        xbar.pack(side="bottom", fill="x")
        ybar.pack(side="right", fill="y")
        self.items.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        self.items.pack(fill="both", expand=True)
        self.items.bind("<<ListboxSelect>>", self.select_prompt)
        ttk.Label(chart_tab, text="平均長の推移（この起動内・測定できた個体）", wraplength=280).pack(anchor="w", pady=3)
        self.chart = tk.Canvas(chart_tab, width=280, height=150, bg="white", highlightthickness=0)
        self.chart.pack()
        ttk.Label(chart_tab, text="緑：全長推定／黄点線：見える部分\n橙：全長保留／灰・？：頭数に含めない候補\n体幅は胴体中央の推定幅です。\nカメラと録画の番号は追跡IDです。重なりで入れ替わる場合があります。", wraplength=280).pack(anchor="w")
        ttk.Label(chart_tab, text="誤検出・見逃しは残ります。\n葉の下の個体は数えられません。\n同じ個体の成長率を表すグラフではありません。", wraplength=280).pack(anchor="w", pady=6)

    def start_improvement(self):
        import subprocess
        import sys
        try:
            subprocess.Popen([sys.executable,str(BASE/'improvement_ui.py'),'--data',str(self.data)],cwd=str(BASE),
                             **({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))
        except OSError as exc:self.tell('改善モードを開けません：'+str(exc))

    def start_review_export(self):
        from archive_review import launch_review_export
        try:
            launch_review_export(self.data/'archive_batch')
            self.tell('保存済みの画像から改善用ZIPを作成しています。完了すると保存フォルダが開きます。')
        except OSError as exc:self.tell('改善用ZIPの作成を起動できません：'+str(exc))

    def start_archive_batch(self):
        import subprocess
        import sys
        try:
            subprocess.Popen([sys.executable,str(BASE/'archive_batch_ui.py'),'--storage-root',str(self.data.parent)],
                             cwd=str(BASE),**({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))
            self.tell('自動収集・解析の画面を開きました。「全アーカイブを自動処理」で開始します。')
        except OSError as exc:
            self.tell('自動収集・解析を起動できません：'+str(exc))

    def tell(self, text):
        self.status.set(text + (f"　保存エラー: {self.io_error}" if self.io_error else ""))

    def write_obs(self, text):
        try:
            temp = self.obs_path.with_suffix(".tmp")
            temp.write_text(text + "\n", encoding="utf-8-sig")
            os.replace(temp, self.obs_path)
            self.io_error = ""
        except OSError as exc:
            self.io_error = str(exc)
            self.status.set(f"OBS用テキストの保存に失敗しました: {exc}")

    def camera_preview(self, frame=None, message="映像待ち"):
        # This preview is never used for measurements, calibration or saving.
        if not hasattr(self, "live_label"):
            return
        label = self.live_label
        if frame is None:
            label.configure(image="", text=message)
            self.live_photo = None
            return
        if not label.winfo_ismapped():
            return
        h,w = frame.shape[:2]
        scale = min(label.winfo_width()/w,label.winfo_height()/h,1.)
        size = (max(1,int(scale*w)),max(1,int(scale*h)))
        preview = cv2.resize(frame,size,interpolation=cv2.INTER_LINEAR)
        if (self.ai_mode == 'live' and not self.ai_failed and self.tracker.space
                and self.tracker.space[0] == frame.shape[:2]):
            for key, point in self.tracker.locations.items():
                x, y = np.rint(point * scale).astype(int)
                color = (190,190,190) if self.tracker.tracks[key].misses else (255,245,70)
                for ink, thickness in [((0,0,0),3),(color,1)]:
                    cv2.putText(preview, str(key), (int(x),int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                                .45, ink, thickness, cv2.LINE_AA)
        self.live_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(preview,cv2.COLOR_BGR2RGB)))
        label.configure(image=self.live_photo,text="")

    def stop_capture(self):
        if hasattr(self,"camera_panel") and str(self.camera_tab) in self.camera_panel.tabs():
            self.camera_panel.select(0)
            self.camera_panel.forget(self.camera_tab)
            self.camera_preview()
        if self.capture:
            self.capture.close()
            self.capture = None

    def reset_source(self, name):
        self.stop_capture()
        self.tracker = LiveTracker()
        self.source = name
        self.frame = None
        self.position = None
        self.ppmm = None
        self.calibration_points = []
        self.calibration_coin = None
        self.coin_reference = None
        self.coin_preview = None
        self.roi = None
        self.points = []
        self.prompt_labels, self.prompt_candidates = [], []
        self.prompt_selected, self.prompt_saved = None, False
        self.candidates = []
        self.mask = None
        self.latest_acquired = None
        self.mode = "auto"
        self.paused = False
        self.ended = False
        self.ai_mode, self.ai_failed, self.ai_pending = "off", False, False
        if self.settings.ai_search == "fine":
            self.show_settings(getattr(self, "standard_settings", replace(self.settings, ai_search="standard")))
        self.new_series()
        self.items.delete(0, "end")
        self.result.set("映像待ち・基準未設定（px）")
        self.write_obs("蚕CHANNEL | 映像待ち | 測定値なし")
        self.tell("映像を読み込んでいます。入力の変更時はmmの基準を解除します。")
        self.render()

    def set_static(self, frame, name):
        self.reset_source(name)
        self.frame = frame
        self.process()
        if self.selected_ai_engine() != 'instance':
            self.tell("静止画です。基準線・測定範囲を指定できます。")

    def open_file(self):
        name = filedialog.askopenfilename(filetypes=[("画像・録画・検証ZIP", "*.png *.jpg *.jpeg *.bmp *.mp4 *.mkv *.avi *.mov *.zip"), ("すべて", "*.*")])
        if not name:
            return
        if Path(name).suffix.lower()=='.zip':
            try:
                from archive_batch import read_sample_zip
                frame,_=read_sample_zip(name)
            except Exception as exc:
                messagebox.showerror('検証ZIPエラー',str(exc));return
            self.set_static(frame,name)
        elif Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            try:
                frame = cv2.imdecode(np.fromfile(name, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("画像を読み込めませんでした。")
            except (OSError, ValueError, cv2.error) as exc:
                messagebox.showerror("画像エラー", str(exc))
                return
            self.set_static(frame, name)
        else:
            self.reset_source(name)
            self.capture = Capture(name)
            self.camera_panel.add(self.camera_tab, text="ライブ")

    def open_camera(self):
        try:
            index = int(self.camera_index.get())
            if index < 0:
                raise ValueError()
        except ValueError:
            messagebox.showerror("カメラ番号", "0以上の整数にしてください。通常は0または1です。")
            return
        self.reset_source(f"camera:{index}")
        self.capture = Capture(index, camera=True)
        self.waiting_first_result = self.selected_ai_engine() == "instance"
        self.camera_panel.add(self.camera_tab,text="ライブ")
        self.camera_panel.select(self.camera_tab)

    def open_data(self):
        return self.open_folder(self.data)

    def open_samples(self):
        return self.open_folder(self.data / "samples")

    def open_folder(self, directory):
        directory = Path(directory).resolve()
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(directory))
            else:
                messagebox.showinfo("保存先", str(directory))
        except OSError as exc:
            self.tell(f"保存先を開けませんでした: {directory}")
            messagebox.showerror("保存先を開けません", f"{directory}\n\n{exc}\n\n『パスをコピー』で保存先をコピーし、エクスプローラーのアドレス欄に貼り付けて開くこともできます。")
            return False
        return True

    def copy_data_path(self):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(str(self.data.resolve()))
        except tk.TclError as exc:
            messagebox.showerror("コピーできません", str(exc))
            return
        self.tell("保存先をコピーしました。エクスプローラーのアドレス欄に貼り付けて開けます。")

    def begin(self, mode):
        if mode == "ai_point" and (self.selected_ai_engine().startswith("scratch") or self.selected_ai_engine() == 'instance'):
            self.tell("この方式は自動で解析します。手動で補正する場合は『手動で体長をなぞる』を使います。")
            return
        if self.frame is None:
            return
        self.paused = True
        if self.capture:
            self.capture.pause.set()
        self.mode = mode
        self.ai_generation += 1
        self.points = []
        self.prompt_labels, self.prompt_candidates = [], []
        self.prompt_selected, self.prompt_saved = None, False
        self.ai_pending = False
        if mode == "ai_point":
            self.mask = None
        self.show_mask.set(False)
        self.items.delete(0, "end")
        self.result.set("一時停止・操作中\n自動測定の更新を停止しています。")
        self.write_obs("蚕CHANNEL | 設定・手動測定中 | 自動測定値なし")
        descriptions = {"calibrate": "基準の長さをmmで入力し、映像内の基準線の両端をクリックしてください。",
                        "coin": "蚕と同じ高さに置いた1円玉の中央付近をクリックしてください。硬貨の外縁を確認してから基準に使います。",
                        "roi": "測定範囲の左上と右下をクリックしてください。定規や配信UIを範囲から外します。",
                        "manual": "一時停止しました。頭の先から尾の先まで、体の中央を曲がりに沿って順にクリックし、確定してください。隠れた部分は測れません。",
                        "ai_point": "一時停止しました。1匹の体の上を左クリックし、『指定した点で再検出』を押します。体に点を追加、背景を右クリックして絞り込めます。"}
        self.tell(descriptions[mode])
        self.render()

    def click(self, event):
        if self.frame is None or self.mode == "auto":
            return
        if getattr(event, "num", 1) == 3 and self.mode != "ai_point":
            return
        x, y = event.x / self.display_scale, event.y / self.display_scale
        h, w = self.frame.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        if self.mode == "coin":
            self.confirm_coin_scale((x, y))
            return
        if self.mode == "ai_point" and self.roi:
            x0, y0, x1, y1 = self.roi
            if not (x0 <= x < x1 and y0 <= y < y1):
                self.tell("蚕と背景の点は、青い測定範囲の枠内に置いてください。")
                return
        self.points.append((x, y))
        if self.mode == "ai_point":
            self.prompt_labels.append(0 if getattr(event, "num", 1) == 3 else 1)
            self.invalidate_prompt()
        if self.mode == "calibrate" and len(self.points) == 2:
            try:
                self.set_calibration(self.points, float(self.known.get()))
            except ValueError as exc:
                self.points = []
                messagebox.showerror("基準線", str(exc))
                return
        elif self.mode == "roi" and len(self.points) == 2:
            a, b = self.points
            roi = (int(min(a[0], b[0])), int(min(a[1], b[1])), int(max(a[0], b[0])), int(max(a[1], b[1])))
            if roi[2] - roi[0] < 20 or roi[3] - roi[1] < 20:
                self.points = []
                messagebox.showerror("範囲", "縦横20px以上の範囲を選んでください。")
                return
            self.roi = roi
            self.new_series()
            self.mode, self.points = "auto", []
            self.process()
            self.tell("測定範囲を設定しました。一時停止中です。再生ボタンで自動測定に戻ります。")
        self.render()

    def set_calibration(self, points, known_mm, *, coin=None):
        self.ppmm = calibrate(points, known_mm)
        self.calibration_points = list(points)
        self.calibration_coin = coin
        self.coin_reference = CoinReference(coin, coin_pattern(self.frame, coin)) if coin is not None else None
        self.new_series()
        self.mode, self.points = "auto", []
        self.process()
        name = "1円玉（直径20 mm）" if coin is not None else "基準線"
        self.tell(f"{name}を設定しました（{self.ppmm:.3f} px/mm）。カメラの位置やズームを変えたら再設定してください。")

    def confirm_coin_scale(self, point):
        rim = find_coin_rim(self.frame, point)
        if rim is None:
            self.tell("硬貨の外縁を確認できません。縁が一周見える画像で試すか、『基準線を2点指定』を使ってください。")
            return
        self.coin_preview = rim
        self.render()
        try:
            accepted = messagebox.askyesno(
                "1円玉で基準を設定",
                "青い円は1円玉の外縁に合っていますか？\n"
                "硬貨が水平で蚕とほぼ同じ高さにある場合は、直径20 mmを基準にします。",
                parent=self.root,
            )
        finally:
            self.coin_preview = None
        if accepted:
            self.set_calibration(rim.diameter_points, ONE_YEN_DIAMETER_MM, coin=rim)
        else:
            self.tell("1円玉の中央をクリックし直すか、『基準線を2点指定』を使ってください。")
        self.render()

    def refresh_coin_scale(self):
        """Validate the confirmed scale on the exact frame being measured."""
        reference = self.coin_reference
        if reference is None:
            return
        visible = reference.is_visible(self.frame)
        if visible == (self.calibration_coin is not None):
            return
        self.calibration_coin = reference.rim if visible else None
        self.calibration_points = reference.rim.diameter_points if visible else []
        self.ppmm = 2 * reference.rim.radius / ONE_YEN_DIAMETER_MM if visible else None
        # Start a new measurement series whenever the units change.
        self.new_series()

    def scale_description(self):
        if getattr(self, "calibration_coin", None) is not None:
            return "1円玉で換算"
        if getattr(self, "coin_reference", None) is not None:
            return "1円玉を確認できないためpx表示"
        return "基準線で換算" if self.ppmm is not None else "基準未設定（px）"

    def undo(self):
        if self.points:
            self.points.pop()
            if self.mode == "ai_point":
                self.prompt_labels.pop()
                self.invalidate_prompt()
            self.render()

    def invalidate_prompt(self):
        self.ai_generation += 1
        self.prompt_candidates = []
        self.prompt_selected, self.prompt_saved = None, False
        self.items.delete(0, "end")
        self.result.set("AI補助・点を指定中\n『指定した点で再検出』を押してください。")
        self.write_obs("蚕CHANNEL | AI補助の候補を指定中 | 体長の測定値なし")

    def request_prompt(self):
        if self.mode != "ai_point" or not any(self.prompt_labels):
            self.tell("『蚕をクリックして拾い直す』を押し、1匹の体の上を左クリックしてください。")
            return
        if self.ai_worker is None:
            self.ai_worker = AIWorker()
        if self.ai_worker.busy:
            self.tell("前のAI処理が動いています。完了後に『指定した点で再検出』を押してください。")
            return
        self.invalidate_prompt()
        job = AIJob(self.frame.copy(), self.position, self.settings, self.roi,
                    (self.series, self.ai_generation), tuple(self.points), tuple(self.prompt_labels))
        if self.ai_worker.submit(job):
            self.tell("指定した蚕の候補を解析中です。同じ静止画での再検出には画像の解析結果を再利用します。")

    def poll_prompt(self, result):
        job = result["job"]
        if self.mode != "ai_point" or job.token != (self.series, self.ai_generation):
            if self.mode == "ai_point":
                self.tell("前のAI処理が終わりました。現在の点で『指定した点で再検出』を押してください。")
            return
        if result["error"] is not None:
            self.tell(result["error"])
            self.result.set("AI補助を実行できませんでした。\n上の案内を確認してください。")
            return
        self.frame, self.position = job.frame, job.position
        self.last_model_info = {}
        self.prompt_candidates = result["candidates"]
        self.items.delete(0, "end")
        for i, c in enumerate(self.prompt_candidates):
            length = f"{c.length_px / (self.ppmm or 1):.1f} {'mm' if self.ppmm else 'px'}" if c.length_px is not None else "中心線を作れません"
            self.items.insert("end", f"拾い直し {i+1}   {length}")
        if self.prompt_candidates:
            self.items.selection_set(0)
            self.show_prompt(0)
            self.tell(f"拾い直し完了（{result['device']}・{result['seconds']:.1f}秒）。右の一覧で候補を切り替え、頭から尾までの輪郭と線を確認してください。")
        else:
            self.result.set("指定した点に合う候補がありません。\n体の別の場所に点を追加して再検出します。")
            self.tell("候補がありません。点を追加するか『1点戻す』で指定を変え、再検出してください。")
        self.render()

    def select_prompt(self, _event=None):
        if self.mode == "ai_point":
            selection = self.items.curselection()
            if selection:
                self.show_prompt(selection[0])

    def show_prompt(self, index):
        if not 0 <= index < len(self.prompt_candidates):
            return
        if self.prompt_selected != index:
            self.prompt_saved = False
        self.prompt_selected = index
        c = self.prompt_candidates[index]
        if c.length_px is None:
            self.result.set("AI補助・未確認の輪郭\n中心線を作れないため保存できません。\n体と背景の点を追加して再検出してください。")
        else:
            unit = "mm" if self.ppmm is not None else "px"
            state = "全身を手動確認・CSV保存済み" if self.prompt_saved else "未確認の候補"
            self.result.set(f"AI補助・{state}\n中心線長 {c.length_px / (self.ppmm or 1):.1f} {unit}\n頭から尾までの全身か確認してください。\n部分的な体は保存しないでください。")
        if not self.prompt_saved:
            self.write_obs("蚕CHANNEL | AI補助の候補を確認中 | 体長の測定値なし")
        self.render()

    def finish_prompt(self):
        if self.mode != "ai_point" or self.prompt_selected is None:
            self.tell("先に蚕をクリックして再検出し、右の候補一覧から全身を捉えた候補を選んでください。")
            return
        c = self.prompt_candidates[self.prompt_selected]
        if c.length_px is None:
            self.tell("中心線を作れない候補は保存できません。点を追加して再検出するか、手動でなぞってください。")
            return
        if self.prompt_saved:
            self.tell("この候補は既にCSVへ保存しました。別の蚕は『蚕をクリックして拾い直す』から始めます。")
            return
        length = c.length_px / (self.ppmm or 1)
        unit = "mm" if self.ppmm is not None else "px"
        stats = {"count": 1, "excluded_regions": 0, "unit": unit,
                 "mean": length, "min": length, "max": length, "lengths": [length]}
        if self.log(stats, "sam_assisted", c.path.tolist()):
            self.prompt_saved = True
            self.result.set(f"AI補助・全身を手動確認\n中心線長 {length:.1f} {unit}\nCSVに保存しました。\n自動候補の集計には含めません。")
            self.write_obs(f"蚕CHANNEL | AI補助・手動確認の静止値 {length:.1f} {unit}")
            self.tell("CSVに保存しました。『検証用ZIPを保存』で、画像・指定した点・選択した輪郭を1つのZIPに残せます。")

    def finish_manual(self):
        if self.mode != "manual" or len(self.points) < 2:
            messagebox.showinfo("手動測定", "手動でなぞるボタンを押し、体の中央を2点以上クリックしてください。")
            return
        length = polyline_length(self.points) / (self.ppmm or 1)
        unit = "mm" if self.ppmm is not None else "px"
        stats = {"count": 1, "excluded_regions": 0, "unit": unit,
                 "mean": length, "min": length, "max": length, "lengths": [length]}
        saved = self.log(stats, "manual", self.points)
        self.result.set(f"手動測定\n体長 {length:.1f} {unit}\n自動候補の集計には含めません。")
        self.write_obs(f"蚕CHANNEL | 手動測定・静止値 {length:.1f} {unit}")
        self.tell(f"手動体長 {length:.1f} {unit}。" + ("CSVに保存しました。" if saved else "保存に失敗しました。"))

    def clear_scale(self):
        self.ppmm, self.calibration_points = None, []
        self.calibration_coin = None
        self.coin_reference = None
        self.mode, self.points = "auto", []
        self.new_series()
        self.process()
        self.tell("基準を解除しました。px単位です。")

    def clear_roi(self):
        self.roi = None
        self.mode, self.points = "auto", []
        self.new_series()
        self.process()

    def use_channel_layout(self, layout="wide"):
        if self.frame is None:
            self.tell("先にOBSの映像または画像・録画を開いてください。")
            return
        self.paused = True
        if self.capture:
            self.capture.pause.set()
        self.roi = channel_roi(self.frame.shape, layout)
        self.mode, self.points = "auto", []
        self.new_series()
        self.process()
        name = "左77%" if layout == "wide" else "左2/3"
        self.tell(f"{name}を測定範囲にしました。右のUIを除外しています。枠を確認し、再生してください。YouTubeのページや操作バーが映る場合は範囲を手動調整します。")

    def save_sample(self):
        if self.frame is None:
            self.tell("検証画像を保存するには、先に映像を開いてください。")
            return None
        h, w = self.frame.shape[:2]
        x0, y0, x1, y1 = self.roi or (0, 0, w, h)
        cropped = self.frame[y0:y1, x0:x1]
        stamp = datetime.now().astimezone()
        stem = f"sample_{stamp.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        directory = self.data / "samples"
        archive_path = directory / f"{stem}.zip"
        temporary_path = directory / f"{stem}.tmp"
        metadata = {
            "app_version":getattr(self,'app_version','') or None,
            "timestamp": stamp.isoformat(timespec="seconds"),
            "source": self.source, "video_seconds": self.position,
            "source_resolution": [w, h], "crop_xyxy": [x0, y0, x1, y1],
            "pixels_per_mm": self.ppmm, "settings": self.settings.dictionary(),
            "candidate_method": ("mobile_sam" if self.mode == "ai_point" else self.selected_ai_engine()) if self.mode == "ai_point" or getattr(self, "ai_mode", "off") != "off" else "threshold",
            "candidate_status": "unverified",
            "model_info": getattr(self, 'last_model_info', {}) or None,
            "individual_sizes":[dimension_record(c,self.ppmm) for c in getattr(self,'candidates',[]) if c.counted],
            "calibration_points_source_xy": self.calibration_points,
            "manual_points_source_xy": self.points if self.mode == "manual" else [],
            "note": "Source pixels without overlays. Detection candidates are not ground-truth labels.",
        }
        coin = getattr(self, "calibration_coin", None)
        if coin is not None:
            metadata["calibration_reference"] = {
                "method": "confirmed_one_yen_rim",
                "diameter_mm": ONE_YEN_DIAMETER_MM,
                "center_source_xy": [coin.x, coin.y],
                "diameter_px": 2 * coin.radius,
            }
        if self.mode == "ai_point" and self.prompt_selected is not None:
            c = self.prompt_candidates[self.prompt_selected]
            metadata["assisted_selection"] = {
                "status": "user_confirmed" if self.prompt_saved else "unverified",
                "prompt_points_source_xy": self.points, "prompt_labels": self.prompt_labels,
                "contour_source_xy": c.contour.reshape(-1, 2).tolist(),
                "centerline_source_xy": c.path.tolist() if c.path is not None else None,
                "length_px": c.length_px,
            }
        try:
            directory.mkdir(exist_ok=True)
            ok, encoded = cv2.imencode(".png", cropped)
            if not ok:
                raise ValueError("PNGの変換に失敗しました。")
            with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr(f"{stem}.png", encoded.tobytes())
                archive.writestr(f"{stem}.json", json.dumps(metadata, ensure_ascii=False, indent=2))
            os.replace(temporary_path, archive_path)
        except (OSError, ValueError, cv2.error) as exc:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            self.tell(f"検証画像の保存に失敗しました: {exc}")
            return None
        self.tell(f"検証用ZIPを保存しました: {archive_path}（画像と設定入り）。『ZIP保存先を開く』でフォルダを開けます。")
        return archive_path

    def apply_settings(self):
        try:
            settings = Settings(**{k: (float(v.get()) if k == "min_aspect" else int(v.get())) for k, v in self.params.items()},
                                appearance="dark" if self.appearance.get() == "暗い蚕" else "light",
                                ai_search=self.settings.ai_search)
            settings.validate()
        except ValueError as exc:
            messagebox.showerror("検出設定", str(exc))
            return
        self.settings = settings
        self.new_series()
        self.mode, self.points = "auto", []
        self.process()
        self.tell("検出設定を適用しました。緑の線が実際の頭から尾までを表すか確認してください。")

    def toggle_pause(self):
        if self.frame is None or self.ended:
            self.tell("映像を開いてください。録画の終端・切断後は入力を開き直します。")
            return
        self.paused = not self.paused if self.mode == "auto" else False
        self.ai_generation += 1
        if getattr(self, "ai_mode", "off") == "single" and not self.paused and self.capture:
            self.ai_mode = "live"
        self.mode, self.points = "auto", []
        if self.capture:
            if self.paused:
                self.camera_preview(message="一時停止中")
                self.capture.pause.set()
            else:
                self.capture.pause.clear()
        self.process()
        self.tell("一時停止中です。" if self.paused else "試験的な候補抽出中です。蚕の認識は未確認です。")

    def start_ai_fine(self):
        if self.selected_ai_engine() == 'instance':
            self.standard_settings = replace(self.settings, ai_search='standard')
            self.start_ai_once(fine=True)
            return
        if self.selected_ai_engine().startswith("scratch"):
            self.tell("自作モデルは『AIでこの画面を解析』を使ってください。詳細探索とクリック補助は従来モデル用です。")
            return
        if self.frame is None:
            self.tell("先に画像または映像を開いてください。")
            return
        # A visible preset for the shared first-instar image, not an age classifier.
        if self.settings.ai_search != "fine":
            self.standard_settings = self.settings
        self.show_settings(Settings(appearance="dark", min_area=30, max_area=4000, ai_search="fine"))
        self.start_ai_once(fine=True)

    def show_settings(self, settings):
        self.settings = settings
        self.appearance.set("暗い蚕" if settings.appearance == "dark" else "明るい蚕")
        for key, var in self.params.items():
            var.set(str(getattr(settings, key)))

    def start_ai_once(self, fine=False, *, adaptive=False):
        if adaptive and self.selected_ai_engine() != 'instance':
            self.tell('縮小画像の再探索は「自動計測（1〜5齢）」で使えます。')
            return
        if self.selected_ai_engine() == 'threshold':
            self.process()
            return
        if self.frame is None:
            self.tell("先に画像または映像を開いてください。")
            return
        if not fine and self.settings.ai_search == "fine":
            self.show_settings(getattr(self, "standard_settings", replace(self.settings, ai_search="standard")))
        else:
            self.settings = replace(self.settings, ai_search="fine" if fine else "standard")
        self.paused = True
        if self.capture:
            self.capture.pause.set()
        self.ai_mode, self.ai_failed = "single", False
        self.mode, self.points = "auto", []
        self.new_series()
        self.adaptive_tiles = adaptive
        self.request_ai(self.frame, self.position)

    def start_ai_live(self):
        if not self.capture or self.ended or self.frame is None:
            self.tell("カメラまたは録画を開いてから使います。静止画には『AIでこの画面を解析』を使ってください。")
            return
        self.ai_mode, self.ai_failed = "live", False
        self.mode, self.points, self.paused = "auto", [], False
        self.capture.pause.clear()
        self.new_series()
        self.request_ai(self.frame, self.position)

    def stop_ai(self):
        self.tracker = LiveTracker()
        if hasattr(self,'ai_engine_choice'):
            self.ai_engine_choice.set('色と形（試験）')
        self.ai_mode, self.ai_failed, self.ai_pending = "off", False, False
        self.mode, self.points = "auto", []
        self.new_series()
        self.process()
        self.tell("色と形による試験的な抽出に戻りました。蚕の認識は未確認です。")

    def request_ai(self, frame, position):
        if self.ai_failed or self.mode != "auto":
            return
        if self.ai_worker is None:
            self.ai_worker = AIWorker()
        if self.ai_worker.busy:
            self.ai_pending = True
            return
        job = AIJob(frame.copy(), position, self.settings, self.roi,
                    (self.series, self.ai_generation), backend=self.selected_ai_engine(),
                    adaptive_tiles=getattr(self, 'adaptive_tiles', False),
                    live_camera=self.ai_mode == 'live' and getattr(self.capture,'camera',False))
        if job.backend == "instance" and self.ai_mode == "live" and self.capture is not None:
            # Only freshly captured frames have current motion coordinates.
            if frame is not self.frame:
                job.motion = self.tracker.advance(frame)
        if self.ai_worker.submit(job):
            self.ai_pending = False
            timing = "蚕を個別に検出・体長を計算しています。初回はモデルを準備します。" if job.backend == 'instance' else ("自作モデルで解析中です。" if job.backend.startswith("scratch") else ("詳細探索中です。CPUでは数分かかる場合があります。" if self.settings.ai_search == "fine" else "AI解析中です。CPUでは数十秒かかる場合があります。"))
            self.tell(timing + "表示中の輪郭は前回の静止結果です。")
            self.write_obs("蚕CHANNEL | AI候補を解析中\n蚕の認識は未確認・体長の測定値なし")

    def poll_ai(self):
        if self.ai_worker is None:
            return
        result = self.ai_worker.receive()
        if result is None:
            return
        job = result["job"]
        if job.prompt_points is not None:
            self.poll_prompt(result)
            return
        current = (self.series, self.ai_generation)
        if (job.token != current or self.mode != "auto" or self.ai_mode == "off"
                or (self.ai_mode == "live" and self.ended)):
            if self.mode == "ai_point":
                self.tell("前のAI処理が終わりました。現在の点で『指定した点で再検出』を押してください。")
            elif self.ai_pending and self.mode == "auto" and self.ai_mode != "off":
                self.ai_pending = False
                self.process()
            return
        if result["error"] is not None:
            self.ai_failed = True
            self.tell(result["error"])
            self.result.set("AI解析を実行できませんでした。\n上の案内を確認してください。")
            self.write_obs("蚕CHANNEL | AI解析を実行できません\n体長の測定値なし")
            return
        # Draw masks only on the exact frame sent to the worker.
        self.frame, self.position = job.frame, job.position
        if self.capture is not None and self.ai_mode == "live":
            self.refresh_coin_scale()
        self.last_model_info = ({key: result.get(key) for key in ('model_version', 'inference_threshold', 'model_sha256')
                                 if result.get(key) is not None} if job.backend.startswith('scratch') or job.backend == 'instance' else {})
        if job.backend == 'instance':
            self.last_model_info.update(result.get('measurement_info',{}))
            if self.capture is not None and self.ai_mode == 'live':
                self.last_model_info['tracking'] = self.tracker.update(
                    job.frame, result['candidates'], self.last_model_info.get('effective_roi') or job.roi,
                    job.position, job.motion)
            self.last_model_info['instances'] = [{'id':c.instance_id,'counted':c.counted,'confidence':c.confidence,'count_reason':c.count_reason,'length_px':c.length_px,'reason':c.reason,'visible_length_px':c.visible_length_px,'visible_note':c.visible_note,'contour_source_xy':c.contour.reshape(-1,2).tolist(),
                **({'review_piece_xy':c.review_piece.reshape(-1,2).tolist()}
                   if getattr(c,'review_piece',None) is not None else {}),
                **dimension_record(c,self.ppmm)} for c in result['candidates']]
        self.candidates = result["candidates"]
        self.mask = result.get("preview_mask") if job.backend.startswith("scratch_preview") else None
        self.show_mask.set(False)
        fine = job.settings.ai_search == "fine"
        version = result.get("model_version")
        name = (f"自作モデル {version}・静止結果" if version else "自作モデル・静止結果") if job.backend.startswith("scratch") else ("AI詳細探索・静止結果" if fine else "AI静止結果")
        prefix = f"{name}（{result['device']}・{result['seconds']:.1f}秒）\n"
        if job.backend == 'instance':
            mode = '縮小画像の再探索' if job.adaptive_tiles else '自動計測・推定'
            tracking = self.last_model_info.get('tracking')
            if tracking is not None:
                mode = "個体追跡中"
                if tracking['waiting']:
                    mode += f"・再検出待ち {tracking['waiting']}件"
            prefix = f"{mode}（{result['device']}・{result['seconds']:.1f}秒）\n"
            if getattr(job,"live_camera",False) and getattr(self,"waiting_first_result",False):
                self.waiting_first_result = False
                if hasattr(self,"camera_panel"):
                    self.camera_panel.select(0)
            self.publish_candidates('auto_instance_estimate',prefix,self.ai_mode == 'single')
            self.tell(f"頭数・サイズを推定しました（{result['seconds']:.1f}秒）。緑は全長、黄点線は見える連続部分だけの参考値です。全長平均に可視部分は含めません。")
            return
        method = "scratch_auto_candidate" if job.backend.startswith("scratch") else ("sam_fine_candidate" if fine else "sam_auto_candidate")
        if job.backend.startswith("scratch_preview"):
            self.publish_candidates("scratch_region_preview", prefix)
            self.tell("青い輪郭は未確認の領域です。体の一部や誤検出も含みます。体長は『手動で体長をなぞる』で確認できます。")
            return
        self.publish_candidates(method, prefix, self.ai_mode == "single")
        self.tell(f"AI解析が完了しました（{result['seconds']:.1f}秒）。緑の線が蚕の全身をたどるか確認してください。部分的な体や誤検出も残ります。")

    def selected_ai_engine(self):
        choice = getattr(self, "ai_engine_choice", None)
        if choice is not None and choice.get() == '自動計測（1〜5齢）':
            return 'instance'
        if choice is not None and choice.get() == '色と形（試験）':
            return 'threshold'
        if choice is not None and choice.get() == "自作輪郭（以前のv6）":
            return "scratch_preview_v6"
        if choice is not None and choice.get().startswith("自作輪郭"):
            return "scratch_preview"
        return "scratch" if choice is not None and choice.get().startswith("自作") else "mobile_sam"

    def change_ai_engine(self, _event=None):
        self.tracker = LiveTracker()
        self.ai_mode, self.ai_failed, self.ai_pending = "off", False, False
        self.paused = True
        if self.capture:
            self.capture.pause.set()
        self.mode, self.points, self.candidates, self.mask = "auto", [], [], None
        self.new_series()
        self.items.delete(0, "end")
        self.show_mask.set(False)
        self.result.set("解析方式を変更しました。\nAI解析はまだ実行していません。\n体長の測定値なし")
        self.render()
        self.write_obs("蚕CHANNEL | 解析方式を変更\n体長の測定値なし")
        self.tell("解析方式を変更しました。画像・範囲を確認してAI解析ボタンを押してください。")
        if self.selected_ai_engine() == 'instance' and self.frame is not None and not self.source.startswith('デモ'):
            self.paused = not bool(self.capture)
            if self.capture:self.capture.pause.clear()
            self.process()

    def log(self, stats, method="auto_candidate", points=None):
        row = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "series": self.series, "source": self.source, "video_seconds": self.position,
            "method": method, "unit": stats["unit"], "count": stats["count"],
            "excluded_regions": stats["excluded_regions"], "mean": stats["mean"],
            "min": stats["min"], "max": stats["max"],
            "lengths": json.dumps(stats["lengths"]), "pixels_per_mm": self.ppmm,
            "resolution": f"{self.frame.shape[1]}x{self.frame.shape[0]}",
            "roi": json.dumps(self.roi), "settings": json.dumps({**self.settings.dictionary(),
                                                                  **(getattr(self, 'last_model_info', {}) if method in {'scratch_auto_candidate','auto_instance_estimate'} else {})}),
            "calibration_points": json.dumps(self.calibration_points),
            "manual_points": json.dumps(points),
        }
        try:
            needs_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if needs_header:
                    writer.writeheader()
                writer.writerow(row)
            self.io_error = ""
            return True
        except OSError as exc:
            self.io_error = str(exc)
            self.tell("CSVの保存に失敗しました。Excelで開いている場合は閉じてください。")
            return False

    def process(self):
        if self.frame is None:
            return
        if getattr(self,'ai_mode','off') == 'off' and self.selected_ai_engine() == 'instance' and not self.source.startswith('デモ'):
            self.ai_mode = 'live' if self.capture else 'single'
            if not self.capture:self.paused = True
        if getattr(self, "ai_mode", "off") != "off":
            if self.ai_mode == "live" and self.paused:
                self.result.set("AIの繰り返し解析を一時停止中\n再生すると現在の設定で解析します。")
                self.write_obs("蚕CHANNEL | AI解析を一時停止中\n体長の測定値なし")
                return
            self.request_ai(self.frame, self.position)
            return
        self.candidates, self.mask = analyze(self.frame, self.settings, self.roi)
        self.publish_candidates()

    def log_counts(self,counts):
        """Separate count records from the existing CSV's length sample count."""
        info=getattr(self,'last_model_info',{})
        row={'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),
             'series':self.series,'source':self.source,'video_seconds':self.position,
             **counts,'model_version':info.get('model_version'),
             'model_sha256':info.get('model_sha256'),
             'resolution':f'{self.frame.shape[1]}x{self.frame.shape[0]}',
             'effective_roi':json.dumps(info.get('effective_roi',self.roi)),
             'count_settings':json.dumps(info.get('count_thresholds',{}))}
        path=self.data/'counts.csv'
        try:
            header=not path.exists() or path.stat().st_size==0
            with path.open('a',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                if header:writer.writeheader()
                writer.writerow(row)
            return True
        except OSError as exc:
            self.io_error=str(exc)
            self.tell('頭数CSVの保存に失敗しました。Excelで開いている場合は閉じてください。')
            return False

    def log_individual_sizes(self):
        """Never write a visible segment into a full-length field or average."""
        rows=[];scale=self.ppmm or 1;unit='mm' if self.ppmm is not None else 'px'
        info=getattr(self,'last_model_info',{})
        stamp=datetime.now().astimezone().isoformat(timespec='seconds')
        for c in self.candidates:
            if not c.counted:continue
            status=('full_estimate' if c.length_px is not None else
                    'visible_segment_estimate' if c.visible_length_px is not None else 'not_measurable')
            rows.append({'timestamp':stamp,'series':self.series,'source':self.source,
                         'video_seconds':self.position,'frame_instance_id':c.instance_id,
                         'length_status':status,'unit':unit,
                         'full_length':None if c.length_px is None else c.length_px/scale,
                         'visible_segment_length':None if c.visible_length_px is None else c.visible_length_px/scale,
                         'full_length_reason':c.reason,'visible_note':c.visible_note,
                         'pixels_per_mm':self.ppmm,'confidence':c.confidence,
                         'model_version':info.get('model_version'),'model_sha256':info.get('model_sha256'),
                         **dimension_record(c,self.ppmm)})
        if not rows:return True
        path=self.data/'individual_sizes.csv';fields=list(rows[0])
        try:
            header=not path.exists() or path.stat().st_size==0
            if not header:
                with path.open(encoding='utf-8-sig',newline='') as f:
                    old_fields=next(csv.reader(f),None)
                if old_fields!=fields:
                    legacy=[name for name in fields if name not in DIMENSION_COLUMNS]
                    if old_fields!=legacy:raise ValueError('個体サイズCSVの列が一致しません。')
                    handle,name=tempfile.mkstemp(prefix='.individual_sizes-',suffix='.tmp',dir=self.data)
                    try:
                        with os.fdopen(handle,'w',encoding='utf-8-sig',newline='') as output,path.open(encoding='utf-8-sig',newline='') as original:
                            writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader()
                            for old in csv.DictReader(original):writer.writerow(old)
                        os.replace(name,path)
                    finally:Path(name).unlink(missing_ok=True)
            with path.open('a',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields)
                if header:writer.writeheader()
                writer.writerows(rows)
            return True
        except (OSError,ValueError) as exc:
            self.io_error=str(exc)
            self.tell('個体サイズCSVの保存に失敗しました。Excelで開いている場合は閉じてください。')
            return False

    def publish_candidates(self, method="auto_candidate", prefix="", force_record=False):
        if method == "scratch_region_preview":
            self.result.set(prefix + "未確認の領域プレビュー\n青：モデルが選んだ領域\n大きな結合領域も表示しています\n体の一部・重なり・誤検出を含みます\n頭数・自動体長は計測しません\n体長は手動計測で確認できます")
            self.items.delete(0, "end")
            for text in ("青い領域が体に沿うか確認します", "葉・容器の誤検出も残っています",
                         "検出マスク表示で白黒に切り替え", "体長の記録は手動計測を使います"):
                self.items.insert("end", text)
            self.write_obs("蚕CHANNEL | 自作モデルの輪郭確認中\n体長の測定値なし")
            self.render()
            return
        stats = summarize(self.candidates, self.ppmm)
        unit = stats["unit"]
        mean = f"{stats['mean']:.1f} {unit}" if stats["mean"] is not None else "--"
        span = f"{stats['min']:.1f}〜{stats['max']:.1f} {unit}" if stats["count"] else "--"
        scale = self.scale_description()
        if method == 'auto_instance_estimate':
            populate_body_widths(self.candidates,self.frame.shape)
            counts=count_summary(self.candidates)
            partials=visible_segment_count(self.candidates)
            size_scale = scale if getattr(self, "coin_reference", None) is not None else (
                "基準設定済み（個体はpx／cm）" if self.ppmm is not None else "cm表示：1円玉か基準線を設定"
            )
            self.result.set(prefix + f"頭数推定 {counts['estimated_count']} 頭（画面内）\n頭数の要確認 {counts['uncertain_regions']} 候補\n全長推定 {counts['measured_count']} 匹分\n全長保留 {counts['unmeasured_count']} 頭（可視部 {partials} 頭）\n全長平均 {mean}\n最小〜最大 {span}\n{size_scale}")
            self.items.delete(0,'end')
            reasons={'low_confidence':'検出の確信度不足','edge':'画面端','fragmented':'輪郭の欠け','branch':'輪郭の分岐','loop':'輪郭の重なり','overlap':'個体の重なり','overlap_at_end':'頭尾の重なり','shape':'形状確認','short':'小さすぎる','outside_mask':'中心線の確認','rechecked_body':'拡大再確認・頭尾は未確認','dark_body_recheck':'明暗反転で再確認・頭尾は未確認','local_contrast_recheck':'周囲との明暗差で再確認・頭尾は未確認','edge_texture_recheck':'画面端で再確認・全身が見えません','rotated_contour_recheck':'重なった輪郭を再確認・頭尾は未確認','rotated_body_recheck':'画像の向きを変えて再確認・頭尾は未確認','reflected_contour_recheck':'反転と拡大で輪郭を再確認・頭尾は未確認','group_texture_recheck':'複数の個体を回転して再確認・頭尾は未確認','dense_group_recheck':'密集した蚕を回転と縮小で再確認・頭尾は未確認','large_body_recheck':'縮小と回転で再確認・頭尾は未確認','possible_coin_rim':'硬貨の縁の可能性','possible_flat_background':'画面端の背景の可能性'}
            for c in sorted(self.candidates, key=lambda item: item.instance_id or 0):
                if not c.counted:continue
                label=f'{c.instance_id:02d}' if c.instance_id is not None else '—'
                dimensions=dimension_text(c,self.ppmm)
                if c.visible_note == 'two_view_visible_segment_overlap_excluded' and c.visible_length_px is not None:
                    dimensions = f'{c.visible_length_px:.1f} px'
                    length_cm = dimension_record(c, self.ppmm)['visible_segment_length_cm']
                    if length_cm is not None:
                        dimensions = f'{10 * length_cm:.3g} mm | ' + dimensions
                detail=(f'全長 {dimensions}' if c.length_px is not None else
                        f'可視部 {dimensions}（全長不明）' if c.visible_length_px is not None else
                        '全長保留：'+reasons.get(c.reason,c.reason))
                self.items.insert('end',f'{label} {detail}')
            stamp=datetime.now().astimezone().strftime('%H:%M:%S')
            self.write_obs(f"蚕CHANNEL | 自動計測・推定 {stamp}\n画面内の頭数推定 {counts['estimated_count']}頭\n全長平均 {mean}（{counts['measured_count']}匹分）\n全長保留 {counts['unmeasured_count']}頭・可視部のみ {partials}頭\n頭数の要確認 {counts['uncertain_regions']}候補\n{scale}")
            now=time.monotonic()
            if (force_record or (not self.paused and not self.ended and now-self.last_log>=10)) and not self.source.startswith('デモ'):
                self.last_log=now
                self.log(stats,method)
                self.log_counts(counts)
                self.log_individual_sizes()
                self.history.append((now,stats['mean']));self.history=self.history[-600:]
            self.render()
            return
        self.result.set(prefix + f"未確認候補 {stats['count']} 領域\n候補線の平均長 {mean}\n最小〜最大 {span}\n除外領域 {stats['excluded_regions']} 個\n{scale}\n※蚕の匹数・体長ではありません")
        self.items.delete(0, "end")
        n = 0
        for c in self.candidates:
            if c.length_px is not None:
                n += 1
                self.items.insert("end", f"候補 {n:02d}   {c.length_px / (self.ppmm or 1):.1f} {unit}")
        state = "停止・静止値" if self.paused or self.ended else ("候補抽出中" if self.capture else "静止画")
        self.write_obs(f"蚕CHANNEL | {state}\n自動検出を調整中・蚕の認識は未確認\n体長の測定値なし")
        now = time.monotonic()
        automatic_due = not self.paused and not self.ended and now - self.last_log >= 10
        if (automatic_due or force_record) and not self.source.startswith("デモ"):
            self.last_log = now
            self.log(stats, method)
            # Keep a fixed 600-sample window, including gaps when no body is measurable.
            self.history.append((now, stats["mean"]))
            self.history = self.history[-600:]
        self.render()

    def render(self):
        if not hasattr(self, "canvas"):
            return
        self.canvas.delete("all")
        if self.frame is None:
            self.resolution.set("")
            self.canvas.create_text(max(320,self.canvas.winfo_width())/2,
                                    max(240,self.canvas.winfo_height())/2,
                                    text="画像・録画を開くか、カメラを接続してください。",
                                    fill="#e7efeb",font=("Yu Gothic UI",13),justify="center",
                                    width=max(280,self.canvas.winfo_width()-50))
            self.draw_chart()
            return
        frame = self.frame.copy()
        if self.show_mask.get() and self.mask is not None:
            frame[:] = 0
            x0, y0, x1, y1 = self.roi or (0, 0, frame.shape[1], frame.shape[0])
            if self.mask.shape == frame.shape[:2]:
                frame[:] = cv2.cvtColor(self.mask, cv2.COLOR_GRAY2BGR)
            else:
                frame[y0:y1, x0:x1] = cv2.cvtColor(self.mask, cv2.COLOR_GRAY2BGR)
        number = 0
        shown = self.candidates if self.mode == "auto" else []
        if self.mode == "ai_point" and self.prompt_selected is not None:
            shown = [self.prompt_candidates[self.prompt_selected]]
        for c in shown:
            instance_mode=self.selected_ai_engine()=='instance' and getattr(self,'ai_mode','off')!='off'
            if instance_mode and not c.counted:
                option = getattr(self, 'show_uncertain', None)
                if option is None or not option.get():
                    continue
                if getattr(c, 'count_reason', '') in ('edge_review', 'occlusion_review', 'crowded_review'):
                    if getattr(c, 'review_piece', None) is not None:
                        cv2.drawContours(frame, [c.review_piece], -1, (255,210,255), 2)
                    x,y = c.contour.reshape(-1,2).mean(0).astype(int)
                    cv2.drawContours(frame, [c.contour], -1, (255,210,255), 2)
                    for ink, thickness in [((0,0,0),4), ((255,210,255),2)]:
                        cv2.putText(frame, "?", (int(x),int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                                    .8, ink, thickness)
                    continue
            color = ((230, 180, 30) if c.reason.startswith("semantic_preview") else
                     ((80, 220, 100) if c.length_px is not None else (0, 165, 255)))
            if instance_mode and not c.counted:color=(140,140,140)
            cv2.drawContours(frame, [c.contour], -1, color, 1)
            if c.path is not None:
                number += 1
                pts = np.rint(c.path).astype(np.int32)
                cv2.polylines(frame, [pts], False, (40, 250, 90), 2)
                x, y = pts[len(pts) // 2]
                label=str(c.instance_id if instance_mode and c.instance_id is not None else number)
                cv2.putText(frame, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 3)
                cv2.putText(frame, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, .65, (80, 255, 110), 1)
            elif instance_mode and c.counted and c.instance_id is not None:
                if c.visible_path is not None:
                    pts=np.rint(c.visible_path).astype(np.int32)
                    for start in range(0,len(pts)-1,20):
                        cv2.polylines(frame,[pts[start:start+12]],False,(20,215,255),2)
                    x,y=pts[len(pts)//2]
                else:x,y=c.contour.reshape(-1,2).mean(0).astype(int)
                cv2.putText(frame,str(c.instance_id),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),3)
                cv2.putText(frame,str(c.instance_id),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,200,255),1)
        if self.roi:
            cv2.rectangle(frame, self.roi[:2], self.roi[2:], (230, 180, 30), 2)
        coin = self.coin_preview or self.calibration_coin
        if coin is not None:
            cv2.circle(frame, (round(coin.x), round(coin.y)), round(coin.radius), (255, 155, 35), 3)
        elif len(self.calibration_points) == 2:
            pts = np.rint(self.calibration_points).astype(np.int32)
            cv2.line(frame, tuple(pts[0]), tuple(pts[1]), (255, 180, 30), 2)
        if self.points:
            pts = np.rint(self.points).astype(np.int32)
            for i, p in enumerate(pts):
                color = ((60, 220, 60) if self.prompt_labels[i] else (40, 60, 255)) if self.mode == "ai_point" else (240, 80, 220)
                cv2.circle(frame, tuple(p), 5, (0, 0, 0), -1)
                cv2.circle(frame, tuple(p), 3, color, -1)
            if self.mode != "ai_point":
                cv2.polylines(frame, [pts], False, (240, 80, 220), 2)
        h, w = frame.shape[:2]
        self.display_scale = min(max(1, self.canvas.winfo_width()) / w,
                                 max(1, self.canvas.winfo_height()) / h, 1.5)
        size = (max(1, int(w * self.display_scale)), max(1, int(h * self.display_scale)))
        self.resolution.set(f"入力  {w} × {h} px")
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if size != image.size:
            method = Image.Resampling.LANCZOS if self.display_scale < 1 else Image.Resampling.BICUBIC
            image = image.resize(size, method)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.draw_chart()

    def draw_chart(self):
        self.chart.delete("all")
        values = [v for _, v in self.history if v is not None]
        if len(values) < 2:
            self.chart.create_text(140, 70, text="有効な記録が2点以上で表示", fill="#555")
            return
        lo, hi = min(values), max(values)
        padding = max((hi - lo) * .1, .5)
        lo, hi = lo - padding, hi + padding
        self.chart.create_text(5, 8, text=f"{hi:.1f} {'mm' if self.ppmm else 'px'}", anchor="nw")
        self.chart.create_text(5, 127, text=f"{lo:.1f}", anchor="nw")
        self.chart.create_line(45, 20, 45, 125, 270, 125, fill="#bbb")
        start, end = self.history[0][0], self.history[-1][0]
        previous = None
        for t, value in self.history:
            if value is None:
                previous = None
                continue
            p = (45 + 220 * (t - start) / max(end - start, 1), 125 - 100 * (value - lo) / (hi - lo))
            if previous is not None:
                self.chart.create_line(*previous, *p, fill="#16816b", width=2)
            self.chart.create_oval(p[0]-2, p[1]-2, p[0]+2, p[1]+2, fill="#16816b", outline="")
            previous = p
        self.chart.create_text(260, 143, text=f"{(end-start)/60:.1f}分間", anchor="e")

    def tick(self):
        self.poll_ai()
        if self.capture:
            try:
                frame, position, acquired = self.capture.frames.get_nowait()
            except queue.Empty:
                if self.capture.terminal and not self.ended:
                    self.ended = True
                    self.ai_generation += 1
                    self.write_obs("蚕CHANNEL | 映像停止 | 現在の測定値なし")
                    self.tell(self.capture.terminal)
                    self.camera_preview(message="映像停止")
            else:
                if not self.paused and not self.ended:
                    self.latest_acquired = acquired
                    due = self.frame is None or time.monotonic() - self.last_analysis >= .5
                    if due:
                        if self.frame is not None and frame.shape[:2] != self.frame.shape[:2]:
                            self.ppmm, self.calibration_points, self.roi = None, [], None
                            self.calibration_coin = None
                            self.coin_reference = None
                            self.frame, self.candidates, self.mask = None, [], None
                            self.tracker = LiveTracker()
                            self.new_series()
                            self.tell("映像解像度が変わったため、基準と範囲を解除しました。")
                        self.last_analysis = time.monotonic()
                        if self.ai_mode == "live":
                            if not self.ai_worker or not self.ai_worker.busy:
                                self.request_ai(frame, position)
                            elif not self.ai_failed:
                                self.tracker.advance(frame)
                        else:
                            self.frame, self.position = frame, position
                            self.refresh_coin_scale()
                            self.process()
                    elif self.ai_mode == "live" and not self.ai_failed:
                        self.tracker.advance(frame)
                    self.camera_preview(frame)
            if self.capture.camera and not self.paused and not self.ended:
                # Drivers sometimes block without reporting an error. Never retain a live value forever.
                if self.latest_acquired is not None and time.monotonic() - self.latest_acquired > 5:
                    self.camera_preview()
                    self.write_obs("蚕CHANNEL | 映像更新待ち | 現在の測定値なし")
        self.root.after(80, self.tick)

    def close(self):
        self.stop_capture()
        if self.ai_worker:
            self.ai_worker.close()
        self.write_obs("蚕CHANNEL | アプリ終了 | 測定値なし")
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    try:
        App(root)
    except OSError as exc:
        messagebox.showerror("保存先エラー", f"アプリのフォルダに書き込めません。書き込み可能な場所に展開してください。\n{exc}")
        root.destroy()
    else:
        root.mainloop()
