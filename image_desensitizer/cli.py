import typer
import os
from typing import Optional, List
from enum import Enum
import logging

from .detector import CompositeDetector
from .processor import ImageProcessor
from .utils import load_image, save_image, check_image_health, get_image_info, ImageLoadError, ImageSaveError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = typer.Typer(help="图片自动化脱敏工具 - 支持人脸、二维码、条形码识别与脱敏处理")

detector = CompositeDetector()
processor = ImageProcessor()


class MaskType(str, Enum):
    pixelate = "pixelate"
    blur = "blur"
    cover = "cover"


class WatermarkPosition(str, Enum):
    top_left = "top-left"
    top_right = "top-right"
    bottom_left = "bottom-left"
    bottom_right = "bottom-right"
    center = "center"


@app.command()
def detect(
    image_path: str = typer.Argument(..., help="输入图片路径"),
    show_info: bool = typer.Option(True, help="是否显示详细信息"),
):
    """
    检测图片中的人脸、二维码、条形码
    """
    try:
        image, _ = load_image(image_path)
        results = detector.detect_all(image)
        
        typer.echo(f"检测结果 - {os.path.basename(image_path)}")
        typer.echo(f"  人脸数量: {len(results['faces'])}")
        typer.echo(f"  二维码数量: {len(results['qrcodes'])}")
        typer.echo(f"  条形码数量: {len(results['barcodes'])}")
        
        if show_info:
            if results['faces']:
                typer.echo("  人脸位置:")
                for i, (x, y, w, h) in enumerate(results['faces']):
                    typer.echo(f"    人脸{i+1}: (x={x}, y={y}, 宽={w}, 高={h})")
            
            if results['qrcodes']:
                typer.echo("  二维码位置:")
                for i, (x, y, w, h) in enumerate(results['qrcodes']):
                    typer.echo(f"    二维码{i+1}: (x={x}, y={y}, 宽={w}, 高={h})")
            
            if results['barcodes']:
                typer.echo("  条形码位置:")
                for i, (x, y, w, h) in enumerate(results['barcodes']):
                    typer.echo(f"    条形码{i+1}: (x={x}, y={y}, 宽={w}, 高={h})")
        
        return results
    
    except ImageLoadError as e:
        typer.echo(f"错误: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def desensitize(
    input_path: str = typer.Argument(..., help="输入图片路径或目录"),
    output_dir: str = typer.Option("output", help="输出目录"),
    mask_type: MaskType = typer.Option(MaskType.pixelate, help="脱敏类型"),
    pixel_size: int = typer.Option(10, help="马赛克像素大小"),
    blur_level: int = typer.Option(25, help="模糊程度"),
    cover_color: str = typer.Option("0,0,0", help="覆盖颜色 (B,G,R格式)"),
    detect_faces: bool = typer.Option(True, help="是否检测并脱敏人脸"),
    detect_qrcodes: bool = typer.Option(True, help="是否检测并脱敏二维码"),
    detect_barcodes: bool = typer.Option(True, help="是否检测并脱敏条形码"),
    recursive: bool = typer.Option(False, help="是否递归处理子目录"),
):
    """
    对图片进行脱敏处理
    """
    # 解析颜色
    try:
        color = tuple(map(int, cover_color.split(',')))
        if len(color) != 3:
            raise ValueError()
    except:
        typer.echo("错误: 颜色格式应为 B,G,R 例如 0,0,0", err=True)
        raise typer.Exit(1)
    
    # 处理单个文件或目录
    if os.path.isfile(input_path):
        _process_single_file(
            input_path, output_dir, mask_type, pixel_size, blur_level, color,
            detect_faces, detect_qrcodes, detect_barcodes
        )
    elif os.path.isdir(input_path):
        _process_directory(
            input_path, output_dir, mask_type, pixel_size, blur_level, color,
            detect_faces, detect_qrcodes, detect_barcodes, recursive
        )
    else:
        typer.echo(f"错误: 路径不存在 - {input_path}", err=True)
        raise typer.Exit(1)


@app.command()
def watermark(
    input_path: str = typer.Argument(..., help="输入图片路径或目录"),
    text: str = typer.Option(..., help="水印文字"),
    output_dir: str = typer.Option("output", help="输出目录"),
    position: WatermarkPosition = typer.Option(WatermarkPosition.bottom_right, help="水印位置"),
    opacity: float = typer.Option(0.3, help="水印透明度 (0-1)"),
    font_size: int = typer.Option(30, help="字体大小"),
    recursive: bool = typer.Option(False, help="是否递归处理子目录"),
):
    """
    批量添加水印
    """
    if os.path.isfile(input_path):
        _add_watermark_single(input_path, output_dir, text, position.value, opacity, font_size)
    elif os.path.isdir(input_path):
        _add_watermark_directory(input_path, output_dir, text, position.value, opacity, font_size, recursive)
    else:
        typer.echo(f"错误: 路径不存在 - {input_path}", err=True)
        raise typer.Exit(1)


@app.command()
def check(
    path: str = typer.Argument(..., help="图片路径或目录"),
    recursive: bool = typer.Option(False, help="是否递归检查子目录"),
):
    """
    检查图片健康状态
    """
    if os.path.isfile(path):
        healthy, info = check_image_health(path)
        status = "健康" if healthy else "异常"
        typer.echo(f"{os.path.basename(path)}: {status} - {info}")
    elif os.path.isdir(path):
        _check_directory(path, recursive)
    else:
        typer.echo(f"错误: 路径不存在 - {path}", err=True)
        raise typer.Exit(1)


def _process_single_file(
    input_path: str, output_dir: str, mask_type: MaskType,
    pixel_size: int, blur_level: int, color: tuple,
    detect_faces: bool, detect_qrcodes: bool, detect_barcodes: bool
):
    """处理单个文件"""
    try:
        typer.echo(f"处理: {os.path.basename(input_path)}")
        
        image, has_transparency = load_image(input_path)
        results = detector.detect_all(image)
        
        # 收集所有需要脱敏的区域
        regions = []
        if detect_faces:
            regions.extend(results['faces'])
        if detect_qrcodes:
            regions.extend(results['qrcodes'])
        if detect_barcodes:
            regions.extend(results['barcodes'])
        
        if not regions:
            typer.echo("  未检测到需要脱敏的区域")
        else:
            typer.echo(f"  检测到 {len(regions)} 个区域需要脱敏")
            
            # 应用脱敏处理
            if mask_type == MaskType.pixelate:
                image = processor.apply_pixelation(image, regions, pixel_size)
            elif mask_type == MaskType.blur:
                image = processor.apply_blur(image, regions, blur_level)
            elif mask_type == MaskType.cover:
                image = processor.apply_cover(image, regions, color)
            
            typer.echo(f"  已应用 {mask_type} 脱敏")
        
        # 保存结果
        filename = os.path.basename(input_path)
        output_path = os.path.join(output_dir, filename)
        save_image(image, output_path, has_transparency)
        
    except ImageLoadError as e:
        typer.echo(f"  错误: {e}", err=True)
    except ImageSaveError as e:
        typer.echo(f"  错误: {e}", err=True)
    except Exception as e:
        typer.echo(f"  处理失败: {str(e)}", err=True)


def _process_directory(
    input_dir: str, output_dir: str, mask_type: MaskType,
    pixel_size: int, blur_level: int, color: tuple,
    detect_faces: bool, detect_qrcodes: bool, detect_barcodes: bool,
    recursive: bool
):
    """处理目录"""
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    
    for root, _, files in os.walk(input_dir):
        # 计算相对路径以保持目录结构
        rel_path = os.path.relpath(root, input_dir)
        current_output_dir = os.path.join(output_dir, rel_path) if rel_path != '.' else output_dir
        
        for file in files:
            if file.lower().endswith(image_extensions):
                input_path = os.path.join(root, file)
                _process_single_file(
                    input_path, current_output_dir, mask_type,
                    pixel_size, blur_level, color,
                    detect_faces, detect_qrcodes, detect_barcodes
                )
        
        if not recursive:
            break


def _add_watermark_single(
    input_path: str, output_dir: str, text: str,
    position: str, opacity: float, font_size: int
):
    """为单个文件添加水印"""
    try:
        typer.echo(f"添加水印: {os.path.basename(input_path)}")
        
        image, has_transparency = load_image(input_path)
        image = processor.add_watermark(image, text, position, opacity, font_size)
        
        filename = os.path.basename(input_path)
        output_path = os.path.join(output_dir, filename)
        save_image(image, output_path, has_transparency)
        
        typer.echo("  水印添加完成")
        
    except ImageLoadError as e:
        typer.echo(f"  错误: {e}", err=True)
    except ImageSaveError as e:
        typer.echo(f"  错误: {e}", err=True)
    except Exception as e:
        typer.echo(f"  处理失败: {str(e)}", err=True)


def _add_watermark_directory(
    input_dir: str, output_dir: str, text: str,
    position: str, opacity: float, font_size: int,
    recursive: bool
):
    """为目录下所有图片添加水印"""
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    
    for root, _, files in os.walk(input_dir):
        rel_path = os.path.relpath(root, input_dir)
        current_output_dir = os.path.join(output_dir, rel_path) if rel_path != '.' else output_dir
        
        for file in files:
            if file.lower().endswith(image_extensions):
                input_path = os.path.join(root, file)
                _add_watermark_single(input_path, current_output_dir, text, position, opacity, font_size)
        
        if not recursive:
            break


def _check_directory(path: str, recursive: bool):
    """检查目录下的所有图片"""
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    total = 0
    healthy = 0
    transparent = 0
    errors = []
    
    for root, _, files in os.walk(path):
        for file in files:
            if file.lower().endswith(image_extensions):
                file_path = os.path.join(root, file)
                is_healthy, info = check_image_health(file_path)
                total += 1
                
                if is_healthy:
                    healthy += 1
                    if "透明" in info:
                        transparent += 1
                
                if not is_healthy or "透明" in info:
                    status = "透明" if "透明" in info else "异常"
                    errors.append(f"{os.path.relpath(file_path, path)}: {status} - {info}")
        
        if not recursive:
            break
    
    typer.echo(f"\n检查完成，共检查 {total} 张图片")
    typer.echo(f"  健康: {healthy} 张")
    typer.echo(f"  透明图片: {transparent} 张")
    typer.echo(f"  异常: {total - healthy + (transparent if 0 else 0)} 张")
    
    if errors:
        typer.echo("\n异常列表:")
        for error in errors:
            typer.echo(f"  {error}")


if __name__ == "__main__":
    app()
