import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import threading
import os


class YOLOVideoDetector:
    """YOLOv8 视频检测 GUI 应用"""

    # ========== 标签映射表（修改此处即可自定义显示名称）==========
    LABEL_MAP = {
        "body": "A",
        "head": "B",
    }
    # ==========================================================

    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 Head & Body Detection")
        self.root.geometry("960x720")
        self.root.resizable(False, False)

        # 动态路径配置
        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
        MODEL_PATH = os.path.join(PROJECT_ROOT, "weights", "best.pt")

        self.conf_threshold = 0.5
        self.iou_threshold = 0.45

        # 加载模型
        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"未找到模型文件: {MODEL_PATH}")
            self.model = YOLO(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("模型加载失败", f"无法加载模型:\n{e}\n\n请确认 weights/best.pt 存在")
            self.root.destroy()
            return

        # 视频状态变量
        self.cap = None
        self.running = False
        self.paused = False
        self.current_frame = None

        # GUI 组件
        self.canvas = tk.Canvas(root, width=960, height=640, bg="black")
        self.canvas.pack(pady=10)

        btn_frame = tk.Frame(root)
        btn_frame.pack()

        tk.Button(btn_frame, text="📂 选择视频", command=self.select_video, width=15).pack(side=tk.LEFT, padx=5)
        self.pause_btn = tk.Button(btn_frame, text="⏸ 暂停", command=self.toggle_pause, width=15, state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="⏹ 停止", command=self.stop_video, width=15).pack(side=tk.LEFT, padx=5)

        self.status_label = tk.Label(root, text="就绪 | 请选择视频文件开始检测", fg="gray")
        self.status_label.pack(pady=5)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def select_video(self):
        path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.flv")]
        )
        if not path:
            return

        self.stop_video()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开视频文件！")
            return

        self.running = True
        self.paused = False
        self.pause_btn.config(state=tk.NORMAL, text="⏸ 暂停")
        filename = os.path.basename(path)
        self.status_label.config(text=f"▶ 正在检测: {filename}", fg="green")
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def _apply_label_map(self, result):
        """将检测结果中的类别名替换为 LABEL_MAP 中定义的显示名称"""
        mapped_names = {
            idx: self.LABEL_MAP.get(name, name)
            for idx, name in result.names.items()
        }
        result.names = mapped_names
        return result

    def _detect_loop(self):
        while self.running and self.cap is not None:
            if self.paused:
                continue

            ret, frame = self.cap.read()
            if not ret:
                self.root.after(0, lambda: self.status_label.config(text="✅ 视频播放完毕", fg="blue"))
                break

            # YOLO 推理 + 标签映射
            results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
            r = self._apply_label_map(results[0])
            annotated = r.plot()

            # BGR → RGB → Tkinter 图像
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb).resize((960, 640), Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(pil_img)

            self.current_frame = tk_img
            self.root.after(0, lambda img=tk_img: self.canvas.create_image(480, 320, image=img))

        self.running = False
        self.root.after(0, lambda: self.pause_btn.config(state=tk.DISABLED))

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="▶ 继续" if self.paused else "⏸ 暂停")
        color = "orange" if self.paused else "green"
        status = "⏸ 已暂停" if self.paused else "▶ 正在检测..."
        self.status_label.config(text=status, fg=color)

    def stop_video(self):
        self.running = False
        self.paused = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.canvas.delete("all")
        self.pause_btn.config(state=tk.DISABLED, text="⏸ 暂停")
        self.status_label.config(text="⏹ 已停止 | 请选择视频文件开始检测", fg="gray")

    def on_close(self):
        self.stop_video()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = YOLOVideoDetector(root)
    root.mainloop()