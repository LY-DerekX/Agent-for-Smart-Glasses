#!/usr/bin/env python3
"""
独立的 TensorRT 导出脚本
用于诊断和修复 TensorRT 导出问题
"""

import sys
from pathlib import Path

# 添加项目路径
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from ultralytics import YOLO
import torch

def main():
    print("=" * 80)
    print("TensorRT 导出诊断脚本")
    print("=" * 80)
    
    # 1. 检查环境
    print("\n[1/5] 检查环境...")
    print(f"  ✓ Python: {sys.version.split()[0]}")
    print(f"  ✓ PyTorch: {torch.__version__}")
    print(f"  ✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  ✓ CUDA version: {torch.version.cuda}")
        print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"  ✓ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 2. 检查 TensorRT
    print("\n[2/5] 检查 TensorRT...")
    try:
        import tensorrt as trt
        print(f"  ✓ TensorRT version: {trt.__version__}")
    except ImportError as e:
        print(f"  ✗ TensorRT not found: {e}")
        print("  → 请运行: conda run -n agent pip install tensorrt")
        return 1
    
    # 3. 检查模型文件
    print("\n[3/5] 检查模型文件...")
    model_path = BASE_DIR / "models" / "yolo11n.pt"
    if not model_path.exists():
        print(f"  ✗ Model not found: {model_path}")
        return 1
    print(f"  ✓ Model found: {model_path}")
    print(f"  ✓ Model size: {model_path.stat().st_size / 1024**2:.1f} MB")
    
    # 4. 加载模型
    print("\n[4/5] 加载 YOLO 模型...")
    try:
        model = YOLO(str(model_path))
        print(f"  ✓ Model loaded successfully")
        print(f"  ✓ Model type: {model.task}")
    except Exception as e:
        print(f"  ✗ Failed to load model: {e}")
        return 1
    
    # 5. 导出 TensorRT
    print("\n[5/5] 导出 TensorRT engine...")
    engine_path = model_path.with_suffix('.engine')
    
    if engine_path.exists():
        print(f"  ! Engine already exists: {engine_path}")
        response = input("  ? Delete and re-export? (y/N): ").strip().lower()
        if response == 'y':
            engine_path.unlink()
            print(f"  ✓ Deleted existing engine")
        else:
            print(f"  → Using existing engine")
            return 0
    
    try:
        print(f"  → Exporting to TensorRT (FP16=True)...")
        print(f"  → This may take 2-5 minutes, please wait...")
        print(f"  → Output file: {engine_path}")
        print()
        
        # 导出参数
        export_args = {
            'format': 'engine',
            'half': True,          # FP16
            'device': 0,           # GPU 0
            'verbose': True,       # 详细输出
            'simplify': True,      # 简化 ONNX
            'workspace': 4,        # 4GB workspace
        }
        
        result = model.export(**export_args)
        
        print()
        print(f"  ✓ Export successful!")
        print(f"  ✓ Engine saved to: {engine_path}")
        print(f"  ✓ Engine size: {engine_path.stat().st_size / 1024**2:.1f} MB")
        
        # 6. 验证导出的引擎
        print("\n[6/6] 验证 TensorRT engine...")
        try:
            test_model = YOLO(str(engine_path), task='detect')
            print(f"  ✓ Engine loaded successfully")
            
            # 测试推理
            import numpy as np
            dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            results = test_model.predict(dummy_img, verbose=False)
            print(f"  ✓ Inference test passed")
            print(f"  ✓ Detected {len(results[0].boxes)} objects in dummy image")
            
        except Exception as e:
            print(f"  ✗ Engine validation failed: {e}")
            return 1
        
        print("\n" + "=" * 80)
        print("✅ TensorRT 导出成功！")
        print("=" * 80)
        print(f"\n现在可以使用以下配置启用 TensorRT 加速：")
        print(f"  visual_pipeline = VisualPerceptionPipeline(")
        print(f"      use_tensorrt=True,")
        print(f"      tensorrt_fp16=True")
        print(f"  )")
        print()
        
        return 0
        
    except Exception as e:
        print(f"\n  ✗ Export failed: {e}")
        print(f"\n错误详情：")
        import traceback
        traceback.print_exc()
        
        print(f"\n可能的解决方案：")
        print(f"  1. 检查 CUDA 和 TensorRT 版本兼容性")
        print(f"  2. 增加 GPU 显存（关闭其他程序）")
        print(f"  3. 尝试使用 FP32: half=False")
        print(f"  4. 减小 workspace: workspace=2")
        
        return 1

if __name__ == "__main__":
    sys.exit(main())

