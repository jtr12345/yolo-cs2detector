import os
import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 Head & Body Detection Training Script")
    
    # ========== 核心训练参数（可根据实际情况修改默认值）==========
    parser.add_argument("--model", type=str, default="yolov8n.pt", 
                        help="预训练模型名称或本地权重路径 (如 yolov8s.pt, best.pt)")
    parser.add_argument("--epochs", type=int, default=100, 
                        help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, 
                        help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=16, 
                        help="批次大小，设为 -1 则自动计算")
    parser.add_argument("--device", type=str, default="0", 
                        help="GPU设备号，如 '0' 或 'cpu'")
    parser.add_argument("--workers", type=int, default=8, 
                        help="数据加载线程数")
    parser.add_argument("--resume", action="store_true", 
                        help="从上次中断的训练继续")
    # ==========================================================
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 动态获取项目根目录
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    
    # 拼接数据集配置文件路径
    DATA_YAML = os.path.join(PROJECT_ROOT, "data", "data.yaml")
    
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(
            f"未找到数据集配置文件: {DATA_YAML}\n"
            f"请确认 data/data.yaml 存在且路径正确"
        )
    
    print("=" * 50)
    print(f"📂 项目根目录: {PROJECT_ROOT}")
    print(f"📄 数据集配置: {DATA_YAML}")
    print(f"🤖 基础模型:   {args.model}")
    print(f"🔢 训练轮数:   {args.epochs}")
    print(f"📐 图像尺寸:   {args.imgsz}")
    print(f"📦 Batch Size: {args.batch}")
    print(f"💻 设备:       {args.device}")
    print("=" * 50)
    
    # 初始化模型
    model = YOLO(args.model)
    
    # 开始训练
    results = model.train(
        data=DATA_YAML,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=os.path.join(PROJECT_ROOT, "runs", "detect"),
        name="train",
        exist_ok=True,
        resume=args.resume,
        
        # 推荐开启的优化选项
        patience=20,          # 早停耐心值
        save=True,            # 保存 checkpoint
        save_period=10,       # 每10轮保存一次
        plots=True,           # 自动生成训练曲线/混淆矩阵等
        verbose=True,
    )
    
    print("\n✅ 训练完成！")
    print(f"📊 最优权重保存在: runs/detect/train/weights/best.pt")


if __name__ == "__main__":
    main()