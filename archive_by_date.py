import argparse
from datetime import datetime
import logging
from pathlib import Path
import shutil
import sys


def setup_logging(log_file: Path | None = None, verbose: bool = False) -> logging.Logger:
    """配置日志系统：默认输出到终端，指定 log_file 时同步写入文件。"""
    logger = logging.getLogger("archiver")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 终端输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 可选的文件日志输出
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_unique_path(target_path: Path) -> Path:
    """如果目标文件已存在，自动追加 _1, _2... 避免覆盖。"""
    if not target_path.exists():
        return target_path

    counter = 1
    while True:
        new_name = f"{target_path.stem}_{counter}{target_path.suffix}"
        candidate = target_path.with_name(new_name)
        if not candidate.exists():
            return candidate
        counter += 1


def archive_files_by_date(
    src_dir: Path,
    dst_dir: Path,
    extensions: list[str],
    move: bool,
    dry_run: bool,
    logger: logging.Logger,
) -> None:
    """递归查找指定后缀文件并按修改日期 (YYYY-MM) 分类归档。"""
    src_path = src_dir.resolve()
    dst_path = dst_dir.resolve()

    if not src_path.is_dir():
        logger.error(f"源目录不存在或不是文件夹: {src_path}")
        sys.exit(1)

    # 自动补齐后缀前的点号并转为小写（兼容输入 jpg 或 .jpg）
    ext_set = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in extensions
    }
    action_name = "移动" if move else "复制"
    success_count = 0
    error_count = 0

    logger.info(
        f"开始扫描: {src_path} -> {dst_path} | 后缀: {sorted(ext_set)} | 模式: {'演习' if dry_run else action_name}"
    )

    for file_path in src_path.rglob("*"):
        if not file_path.is_file() or file_path.is_relative_to(dst_path):
            continue

        if file_path.suffix.lower() not in ext_set:
            logger.debug(f"跳过不匹配文件: {file_path}")
            continue

        try:
            mtime = file_path.stat().st_mtime
            date_folder = datetime.fromtimestamp(mtime).strftime("%Y-%m")
            target_dir = dst_path / date_folder
            target_file = get_unique_path(target_dir / file_path.name)

            if dry_run:
                logger.info(f"[演习] 将{action_name}: {file_path} -> {target_file}")
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                if move:
                    shutil.move(file_path, target_file)
                else:
                    shutil.copy2(file_path, target_file)
                logger.info(f"[完成] 已{action_name}: {target_file}")

            success_count += 1
        except (OSError, shutil.Error) as e:
            logger.error(f"处理失败 {file_path}: {e}")
            error_count += 1

    logger.info(f"归档结束：成功 {success_count} 个，失败 {error_count} 个。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="递归查找指定类型文件，并按修改日期 (YYYY-MM) 分类归档。"
    )
    parser.add_argument("src", type=Path, help="源目录路径")
    parser.add_argument("dst", type=Path, help="归档目标目录路径")
    parser.add_argument(
        "-e", "--ext",
        nargs="+",
        default=[".jpg", ".jpeg", ".png", ".pdf"],
        help="要归档的文件后缀列表（默认: .jpg .jpeg .png .pdf）",
    )
    parser.add_argument(
        "-m", "--move",
        action="store_true",
        help="移动文件（默认行为为保留元数据的复制）",
    )
    parser.add_argument(
        "-n", "--dry-run",
        action="store_true",
        help="演习模式：仅打印计划执行的操作，不实际修改磁盘",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="将日志同步保存到指定文件（例如: ./logs/archive.log）",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="输出更详细的调试日志（包含被跳过的文件）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logging(log_file=args.log_file, verbose=args.verbose)
    archive_files_by_date(
        src_dir=args.src,
        dst_dir=args.dst,
        extensions=args.ext,
        move=args.move,
        dry_run=args.dry_run,
        logger=logger,
    )


if __name__ == "__main__":
    main()