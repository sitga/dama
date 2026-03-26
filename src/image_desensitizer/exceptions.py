"""自定义异常类."""


class ImageDesensitizeError(Exception):
    """图片脱敏基础异常."""

    pass


class CorruptedImageError(ImageDesensitizeError):
    """图片损坏异常."""

    def __init__(self, path: str, message: str = ""):
        self.path = path
        self.message = message or f"图片文件损坏或无法读取: {path}"
        super().__init__(self.message)


class TransparentImageError(ImageDesensitizeError):
    """透明图片异常."""

    def __init__(self, path: str, message: str = ""):
        self.path = path
        self.message = message or f"透明图片处理受限: {path}"
        super().__init__(self.message)


class PermissionError(ImageDesensitizeError):
    """权限不足异常."""

    def __init__(self, path: str, message: str = ""):
        self.path = path
        self.message = message or f"无权限访问文件: {path}"
        super().__init__(self.message)


class DetectionError(ImageDesensitizeError):
    """检测失败异常."""

    def __init__(self, message: str = "检测过程出错"):
        self.message = message
        super().__init__(self.message)


class ProcessingError(ImageDesensitizeError):
    """处理失败异常."""

    def __init__(self, message: str = "图片处理过程出错"):
        self.message = message
        super().__init__(self.message)
