"""命令行接口模块"""

import os
import typer
from typing import Optional, List
from pathlib import Path
from enum import Enum

from .processor import BatchProcessor, ProcessingConfig, create_processor
from .masker import MaskType
from .watermark import WatermarkPosition


app = typer.Typer(help="图片自动化脱敏工具 - 人脸马赛克、二维码模糊、批量水印、批量导出")


class MaskTypeChoice(str, Enum):
    """打码类型选择"""
    MOSAIC = "mosaic"
    BLUR = "blur"
    SOLID = "solid"
    PIXELATE = "pixelate"


class PositionChoice(str, Enum):
    """水印位置选择"""
    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_RIGHT = "bottom_right"
    CENTER = "center"
    TILE = "tile"


@app.command()
def process(
    input_path: str = typer.Argument(..., help="输入图片路径或目录"),
    output_dir: Optional[str] = typer.Option(None, "-o", "--output", help="输出目录"),
    mask_type: MaskTypeChoice = typer.Option(MaskTypeChoice.MOSAIC, "-m", "--mask-type", help="打码类型"),
    strength: int = typer.Option(10, "-s", "--strength", help="打码强度"),
    no_face: bool = typer.Option(False, "--no-face", help="不检测人脸"),
    no_code: bool = typer.Option(False, "--no-code", help="不检测二维码/条形码"),
    watermark: Optional[str] = typer.Option(None, "-w", "--watermark", help="水印文字"),
    watermark_image: Optional[str] = typer.Option(None, "--watermark-image", help="水印图片路径"),
    watermark_opacity: float = typer.Option(0.5, "--watermark-opacity", help="水印透明度"),
    watermark_position: PositionChoice = typer.Option(PositionChoice.BOTTOM_RIGHT, "--watermark-position", help="水印位置"),
    recursive: bool = typer.Option(False, "-r", "--recursive", help="递归处理子目录"),
    workers: int = typer.Option(4, "-j", "--workers", help="并行工作线程数"),
    output_format: str = typer.Option("jpg", "-f", "--format", help="输出格式"),
    quality: int = typer.Option(95, "-q", "--quality", help="输出质量"),
    suffix: str = typer.Option("_masked", "--suffix", help="输出文件名后缀")
):
    """
    处理图片：检测人脸/二维码并打码

    示例:
        dama process image.jpg
        dama process ./photos -o ./output -r
        dama process image.jpg -m blur -w "机密文件"
    """
    mask_type_map = {
        MaskTypeChoice.MOSAIC: MaskType.MOSAIC,
        MaskTypeChoice.BLUR: MaskType.BLUR,
        MaskTypeChoice.SOLID: MaskType.SOLID,
        MaskTypeChoice.PIXELATE: MaskType.PIXELATE
    }

    position_map = {
        PositionChoice.TOP_LEFT: WatermarkPosition.TOP_LEFT,
        PositionChoice.TOP_RIGHT: WatermarkPosition.TOP_RIGHT,
        PositionChoice.BOTTOM_LEFT: WatermarkPosition.BOTTOM_LEFT,
        PositionChoice.BOTTOM_RIGHT: WatermarkPosition.BOTTOM_RIGHT,
        PositionChoice.CENTER: WatermarkPosition.CENTER,
        PositionChoice.TILE: WatermarkPosition.TILE
    }

    config = ProcessingConfig(
        detect_faces=not no_face,
        detect_codes=not no_code,
        mask_type=mask_type_map[mask_type],
        mask_strength=strength,
        add_watermark=watermark is not None or watermark_image is not None,
        watermark_text=watermark,
        watermark_image=watermark_image,
        watermark_opacity=watermark_opacity,
        watermark_position=position_map[watermark_position],
        output_format=output_format,
        output_quality=quality,
        output_suffix=suffix,
        num_workers=workers
    )

    processor = BatchProcessor(config)

    input_path_obj = Path(input_path)

    if input_path_obj.is_file():
        typer.echo(f"处理文件: {input_path}")
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"{input_path_obj.stem}{suffix}.{output_format}")
        else:
            output_path = None
        result = processor.process_single(input_path, output_path)
        if result.success:
            typer.echo(f"[OK] 处理成功: {result.output_path}")
            typer.echo(f"  检测到人脸: {result.faces_detected}, 二维码/条形码: {result.codes_detected}")
        else:
            typer.echo(f"[FAIL] 处理失败: {result.error}", err=True)
            raise typer.Exit(1)

    elif input_path_obj.is_dir():
        typer.echo(f"处理目录: {input_path}")

        def progress_callback(completed: int, total: int, result):
            status = "[OK]" if result.success else "[FAIL]"
            typer.echo(f"[{completed}/{total}] {status} {result.input_path}")

        results = processor.process_directory(
            input_path, output_dir, recursive=recursive
        )

        success_count = sum(1 for r in results if r.success)
        fail_count = len(results) - success_count

        typer.echo(f"\n处理完成: 成功 {success_count}, 失败 {fail_count}")

        if fail_count > 0:
            typer.echo("\n失败文件:")
            for r in results:
                if not r.success:
                    typer.echo(f"  - {r.input_path}: {r.error}")

    else:
        typer.echo(f"错误: 路径不存在 - {input_path}", err=True)
        raise typer.Exit(1)


@app.command()
def detect(
    input_path: str = typer.Argument(..., help="输入图片路径"),
    face: bool = typer.Option(True, "--face/--no-face", help="检测人脸"),
    code: bool = typer.Option(True, "--code/--no-code", help="检测二维码/条形码")
):
    """
    仅检测人脸/二维码，不进行打码处理

    示例:
        dama detect image.jpg
        dama detect image.jpg --no-face
    """
    from .image_loader import ImageLoader
    from .face_detector import FaceDetector
    from .code_detector import CodeDetector

    try:
        image = ImageLoader.load(input_path)

        if face:
            detector = FaceDetector()
            faces = detector.detect(image)
            typer.echo(f"检测到 {len(faces)} 个人脸:")
            for i, f in enumerate(faces, 1):
                typer.echo(f"  {i}. 位置: ({f.x}, {f.y}), 大小: {f.width}x{f.height}")

        if code:
            detector = CodeDetector()
            codes = detector.detect(image)
            typer.echo(f"检测到 {len(codes)} 个码:")
            for i, c in enumerate(codes, 1):
                typer.echo(f"  {i}. 类型: {c.code_type.value}, 位置: ({c.x}, {c.y}), 大小: {c.width}x{c.height}")
                if c.data:
                    typer.echo(f"     内容: {c.data[:50]}...")

    except Exception as e:
        typer.echo(f"错误: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def watermark(
    input_path: str = typer.Argument(..., help="输入图片路径或目录"),
    text: Optional[str] = typer.Option(None, "-t", "--text", help="水印文字"),
    image: Optional[str] = typer.Option(None, "-i", "--image", help="水印图片路径"),
    output_dir: Optional[str] = typer.Option(None, "-o", "--output", help="输出目录"),
    opacity: float = typer.Option(0.5, "--opacity", help="水印透明度"),
    position: PositionChoice = typer.Option(PositionChoice.BOTTOM_RIGHT, "-p", "--position", help="水印位置"),
    font_size: int = typer.Option(36, "--font-size", help="字体大小")
):
    """
    添加水印

    示例:
        dama watermark image.jpg -t "机密文件"
        dama watermark ./photos -t "版权所有" -o ./output
    """
    from .image_loader import ImageLoader
    from .watermark import WatermarkProcessor, WatermarkPosition

    if not text and not image:
        typer.echo("错误: 请指定水印文字 (--text) 或水印图片 (--image)", err=True)
        raise typer.Exit(1)

    position_map = {
        PositionChoice.TOP_LEFT: WatermarkPosition.TOP_LEFT,
        PositionChoice.TOP_RIGHT: WatermarkPosition.TOP_RIGHT,
        PositionChoice.BOTTOM_LEFT: WatermarkPosition.BOTTOM_LEFT,
        PositionChoice.BOTTOM_RIGHT: WatermarkPosition.BOTTOM_RIGHT,
        PositionChoice.CENTER: WatermarkPosition.CENTER,
        PositionChoice.TILE: WatermarkPosition.TILE
    }

    processor = WatermarkProcessor(
        opacity=opacity,
        position=position_map[position],
        font_size=font_size
    )

    input_path_obj = Path(input_path)

    if input_path_obj.is_file():
        typer.echo(f"处理文件: {input_path}")
        img = ImageLoader.load(input_path)

        if text:
            result = processor.add_text_watermark(img, text)
        else:
            import cv2
            wm_img = cv2.imread(image)
            if wm_img is None:
                typer.echo(f"错误: 无法读取水印图片 - {image}", err=True)
                raise typer.Exit(1)
            result = processor.add_image_watermark(img, wm_img)

        if output_dir:
            output_path = Path(output_dir) / f"{input_path_obj.stem}_watermarked.jpg"
        else:
            output_path = f"{input_path_obj.stem}_watermarked.jpg"

        ImageLoader.save(result, str(output_path))
        typer.echo(f"[OK] 已保存: {output_path}")

    elif input_path_obj.is_dir():
        typer.echo(f"处理目录: {input_path}")
        import os
        import cv2

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        wm_img = cv2.imread(image) if image else None

        for file in os.listdir(input_path):
            if Path(file).suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                file_path = os.path.join(input_path, file)
                try:
                    img = ImageLoader.load(file_path)

                    if text:
                        result = processor.add_text_watermark(img, text)
                    else:
                        result = processor.add_image_watermark(img, wm_img)

                    if output_dir:
                        output_path = os.path.join(output_dir, f"{Path(file).stem}_watermarked.jpg")
                    else:
                        output_path = os.path.join(input_path, f"{Path(file).stem}_watermarked.jpg")

                    ImageLoader.save(result, output_path)
                    typer.echo(f"[OK] {file}")

                except Exception as e:
                    typer.echo(f"[FAIL] {file}: {e}")

        typer.echo("处理完成")

    else:
        typer.echo(f"错误: 路径不存在 - {input_path}", err=True)
        raise typer.Exit(1)


@app.command()
def info(input_path: str = typer.Argument(..., help="图片路径")):
    """
    查看图片信息

    示例:
        dama info image.jpg
    """
    from .image_loader import ImageLoader

    try:
        info = ImageLoader.get_info(input_path)

        typer.echo(f"图片信息: {info['path']}")
        typer.echo(f"  尺寸: {info['width']} x {info['height']}")
        typer.echo(f"  格式: {info['format']}")
        typer.echo(f"  模式: {info['mode']}")
        typer.echo(f"  透明通道: {'是' if info['has_transparency'] else '否'}")

    except Exception as e:
        typer.echo(f"错误: {e}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
