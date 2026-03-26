"""命令行接口 - Typer CLI."""

from pathlib import Path
from typing import List, Optional

import typer
from typing_extensions import Annotated

from .detector import DetectorPipeline
from .exceptions import ImageDesensitizeError
from .processor import BlurMethod, ImageProcessor
from .utils import is_valid_image
from .watermark import WatermarkPosition, WatermarkProcessor

app = typer.Typer(
    name="img-desens",
    help="图片自动化脱敏工具 - 人脸马赛克、二维码模糊、批量水印",
    add_completion=False,
)


def _get_image_files(paths: List[Path], recursive: bool = False) -> List[Path]:
    """获取图片文件列表."""
    image_files = []
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

    for path in paths:
        if path.is_file() and path.suffix.lower() in valid_extensions:
            image_files.append(path)
        elif path.is_dir():
            if recursive:
                for ext in valid_extensions:
                    image_files.extend(path.rglob(f"*{ext}"))
                    image_files.extend(path.rglob(f"*{ext.upper()}"))
            else:
                for ext in valid_extensions:
                    image_files.extend(path.glob(f"*{ext}"))
                    image_files.extend(path.glob(f"*{ext.upper()}"))

    return list(set(image_files))


@app.command()
def process(
    input_path: Annotated[
        Path,
        typer.Argument(help="输入图片路径或目录"),
    ],
    output_path: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="输出路径或目录"),
    ] = None,
    method: Annotated[
        BlurMethod,
        typer.Option("--method", "-m", help="脱敏方法"),
    ] = BlurMethod.MOSAIC,
    detect_faces: Annotated[
        bool,
        typer.Option("--faces/--no-faces", help="启用人脸检测"),
    ] = True,
    detect_qrcodes: Annotated[
        bool,
        typer.Option("--qrcodes/--no-qrcodes", help="启用二维码检测"),
    ] = True,
    face_method: Annotated[
        Optional[BlurMethod],
        typer.Option("--face-method", help="人脸专用脱敏方法"),
    ] = None,
    qrcode_method: Annotated[
        Optional[BlurMethod],
        typer.Option("--qrcode-method", help="二维码专用脱敏方法"),
    ] = None,
    mosaic_size: Annotated[
        int,
        typer.Option("--mosaic-size", help="马赛克块大小"),
    ] = 10,
    blur_kernel: Annotated[
        int,
        typer.Option("--blur-kernel", help="高斯模糊核大小"),
    ] = 51,
    padding: Annotated[
        int,
        typer.Option("--padding", "-p", help="检测框扩展像素"),
    ] = 0,
    min_confidence: Annotated[
        float,
        typer.Option("--confidence", "-c", help="最小置信度"),
    ] = 0.5,
    recursive: Annotated[
        bool,
        typer.Option("--recursive", "-r", help="递归处理子目录"),
    ] = False,
    preview: Annotated[
        bool,
        typer.Option("--preview", help="仅预览检测框,不打码"),
    ] = False,
):
    """处理图片,自动检测并脱敏敏感信息."""
    if not input_path.exists():
        typer.echo(f"错误: 输入路径不存在: {input_path}", err=True)
        raise typer.Exit(1)

    # 获取输入文件列表
    if input_path.is_file():
        input_files = [input_path]
    else:
        input_files = _get_image_files([input_path], recursive)

    if not input_files:
        typer.echo("未找到有效的图片文件")
        raise typer.Exit(1)

    # 确定输出路径
    if output_path is None:
        if input_path.is_file():
            output_path = input_path.parent / f"{input_path.stem}_desensitized{input_path.suffix}"
        else:
            output_path = input_path.parent / "desensitized"

    # 创建处理器
    processor = ImageProcessor(
        detect_faces=detect_faces,
        detect_qrcodes=detect_qrcodes,
    )

    # 处理文件
    success_count = 0
    fail_count = 0
    total_detections = 0

    with typer.progressbar(input_files, label="处理中") as progress:
        for img_path in progress:
            try:
                if input_path.is_dir():
                    # 保持目录结构
                    rel_path = img_path.relative_to(input_path)
                    out_path = output_path / rel_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                else:
                    out_path = output_path

                if preview:
                    processor.preview_detections(
                        img_path,
                        output_path=out_path,
                        min_confidence=min_confidence,
                    )
                else:
                    _, detections = processor.process(
                        img_path,
                        method=method,
                        output_path=out_path,
                        face_method=face_method,
                        qrcode_method=qrcode_method,
                        mosaic_block_size=mosaic_size,
                        blur_kernel_size=blur_kernel,
                        padding=padding,
                        min_confidence=min_confidence,
                    )
                    total_detections += len(detections)

                success_count += 1
            except ImageDesensitizeError as e:
                typer.echo(f"\n处理失败 {img_path}: {e}", err=True)
                fail_count += 1
            except Exception as e:
                typer.echo(f"\n未知错误 {img_path}: {e}", err=True)
                fail_count += 1

    typer.echo(f"\n处理完成: 成功 {success_count}, 失败 {fail_count}")
    if not preview:
        typer.echo(f"共检测到 {total_detections} 个敏感区域")


@app.command()
def detect(
    input_path: Annotated[
        Path,
        typer.Argument(help="输入图片路径"),
    ],
    detect_faces: Annotated[
        bool,
        typer.Option("--faces/--no-faces", help="启用人脸检测"),
    ] = True,
    detect_qrcodes: Annotated[
        bool,
        typer.Option("--qrcodes/--no-qrcodes", help="启用二维码检测"),
    ] = True,
    min_confidence: Annotated[
        float,
        typer.Option("--confidence", "-c", help="最小置信度"),
    ] = 0.5,
):
    """检测图片中的敏感信息,输出检测结果."""
    if not input_path.exists():
        typer.echo(f"错误: 输入路径不存在: {input_path}", err=True)
        raise typer.Exit(1)

    if input_path.is_dir():
        typer.echo("错误: detect 命令只支持单个图片文件", err=True)
        raise typer.Exit(1)

    detector = DetectorPipeline(
        detect_faces=detect_faces,
        detect_qrcodes=detect_qrcodes,
    )

    try:
        detections = detector.detect(input_path)
    except ImageDesensitizeError as e:
        typer.echo(f"检测失败: {e}", err=True)
        raise typer.Exit(1)

    # 过滤并显示结果
    filtered = [d for d in detections if d.confidence >= min_confidence]

    if not filtered:
        typer.echo("未检测到敏感信息")
        return

    typer.echo(f"检测到 {len(filtered)} 个敏感区域:")
    for i, det in enumerate(filtered, 1):
        x, y, w, h = det.bbox
        typer.echo(f"  {i}. {det.label}: 位置({x}, {y}, {w}x{h}), 置信度 {det.confidence:.2f}")


@app.command()
def watermark(
    input_path: Annotated[
        Path,
        typer.Argument(help="输入图片路径或目录"),
    ],
    output_path: Annotated[
        Path,
        typer.Option("--output", "-o", help="输出路径或目录"),
    ],
    watermark_type: Annotated[
        str,
        typer.Option("--type", "-t", help="水印类型: text 或 image"),
    ] = "text",
    text: Annotated[
        Optional[str],
        typer.Option(help="文字水印内容"),
    ] = None,
    watermark_image: Annotated[
        Optional[Path],
        typer.Option("--watermark-image", "-w", help="图片水印路径"),
    ] = None,
    position: Annotated[
        WatermarkPosition,
        typer.Option("--position", "-p", help="水印位置"),
    ] = WatermarkPosition.BOTTOM_RIGHT,
    font_size: Annotated[
        int,
        typer.Option("--font-size", "-f", help="字体大小"),
    ] = 30,
    scale: Annotated[
        float,
        typer.Option("--scale", "-s", help="图片水印缩放比例"),
    ] = 0.2,
    alpha: Annotated[
        float,
        typer.Option("--alpha", "-a", help="透明度 (0-1)"),
    ] = 0.5,
    recursive: Annotated[
        bool,
        typer.Option("--recursive", "-r", help="递归处理子目录"),
    ] = False,
):
    """批量添加水印."""
    if not input_path.exists():
        typer.echo(f"错误: 输入路径不存在: {input_path}", err=True)
        raise typer.Exit(1)

    # 获取输入文件列表
    if input_path.is_file():
        input_files = [input_path]
    else:
        input_files = _get_image_files([input_path], recursive)

    if not input_files:
        typer.echo("未找到有效的图片文件")
        raise typer.Exit(1)

    # 参数验证
    if watermark_type == "text" and text is None:
        typer.echo("错误: 文字水印需要提供 --text 参数", err=True)
        raise typer.Exit(1)

    if watermark_type == "image" and (watermark_image is None or not watermark_image.exists()):
        typer.echo("错误: 图片水印需要提供有效的 --watermark-image 参数", err=True)
        raise typer.Exit(1)

    # 确定输出路径
    if input_path.is_dir() and not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)

    processor = WatermarkProcessor()

    success_count = 0
    fail_count = 0

    with typer.progressbar(input_files, label="添加水印") as progress:
        for img_path in progress:
            try:
                if input_path.is_dir():
                    rel_path = img_path.relative_to(input_path)
                    out_path = output_path / rel_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                else:
                    out_path = output_path

                if watermark_type == "text":
                    processor.add_text_watermark(
                        img_path,
                        text=text,
                        position=position,
                        font_size=font_size,
                        output_path=out_path,
                    )
                else:
                    processor.add_image_watermark(
                        img_path,
                        watermark_path=watermark_image,
                        position=position,
                        scale=scale,
                        alpha=alpha,
                        output_path=out_path,
                    )

                success_count += 1
            except Exception as e:
                typer.echo(f"\n处理失败 {img_path}: {e}", err=True)
                fail_count += 1

    typer.echo(f"\n处理完成: 成功 {success_count}, 失败 {fail_count}")


def main():
    """CLI入口点."""
    app()


if __name__ == "__main__":
    main()
