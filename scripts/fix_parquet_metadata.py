#!/usr/bin/env python3
"""清除 LeRobot v3.0 转换到 v2.1 时遗留的 huggingface metadata。

当从 LeRobot v3.0 降级到 v2.1 时，parquet 文件中可能保留 v3.0 的 schema 
metadata，这会导致 datasets 库在读取时尝试解析不支持的 Feature 类型（如 
List），从而报错。

使用方法:
    uv run scripts/fix_parquet_metadata.py /path/to/dataset
"""

import sys
from pathlib import Path
import pyarrow.parquet as pq


def fix_parquet_metadata(parquet_file: Path) -> bool:
    """修复单个 parquet 文件的 metadata。
    
    Args:
        parquet_file: parquet 文件路径
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # 读取原始文件
        table = pq.read_table(parquet_file)
        
        # 检查是否有 huggingface metadata
        has_huggingface = any(k.startswith(b'huggingface') for k in table.schema.metadata.keys())
        if not has_huggingface:
            print(f"跳过 {parquet_file.name} - 无需修复")
            return True
        
        # 移除 huggingface metadata
        new_metadata = {k: v for k, v in table.schema.metadata.items() 
                       if not k.startswith(b'huggingface')}
        new_schema = table.schema.with_metadata(new_metadata)
        new_table = table.cast(new_schema)
        
        # 写回原文件（覆盖）
        pq.write_table(new_table, parquet_file)
        print(f"✓ 已修复 {parquet_file.name}")
        return True
        
    except Exception as e:
        print(f"✗ 修复失败 {parquet_file.name}: {e}")
        return False


def main():
    if len(sys.argv) != 2:
        print("用法：python scripts/fix_parquet_metadata.py <dataset_path>")
        print("\n示例:")
        print("  uv run scripts/fix_parquet_metadata.py /hard_disk/lerobot/dataset/tianyi/test_20260114/apple_in_basket_20260112_simple_cleaned_v21")
        sys.exit(1)
    
    dataset_path = Path(sys.argv[1])
    
    if not dataset_path.exists():
        print(f"错误：数据集路径不存在：{dataset_path}")
        sys.exit(1)
    
    print(f"正在处理数据集：{dataset_path}")
    
    # 查找所有 parquet 文件
    parquet_files = list(dataset_path.glob("data/**/*.parquet"))
    
    if not parquet_files:
        print("未找到任何 parquet 文件")
        sys.exit(0)
    
    print(f"找到 {len(parquet_files)} 个 parquet 文件")
    
    # 修复所有文件
    success_count = 0
    for pq_file in parquet_files:
        if fix_parquet_metadata(pq_file):
            success_count += 1
    
    print(f"\n完成！成功修复 {success_count}/{len(parquet_files)} 个文件")
    
    if success_count == len(parquet_files):
        print("✓ 所有文件都已修复，现在可以正常运行 compute_norm_stats.py 了")
    else:
        print("⚠ 部分文件修复失败，请检查错误信息")
        sys.exit(1)


if __name__ == "__main__":
    main()
