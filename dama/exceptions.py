"""自定义异常模块"""


class DamaError(Exception):
    """脱敏工具基础异常"""
    pass


class ImageCorruptedError(DamaError):
    """损坏图片异常"""
    def __init__(self, path: str, message: str = "图片文件已损坏"):
        self.path = path
        self.message = message
        super().__init__(f"{message}: {path}")


class TransparentImageError(DamaError):
    """透明图片异常"""
    def __init__(self, path: str, message: str = "图片包含透明通道，需要特殊处理"):
        self.path = path
        self.message = message
        super().__init__(f"{message}: {path}")


class PermissionDeniedError(DamaError):
    """权限拒绝异常"""
    def __init__(self, path: str, message: str = "无权限访问文件"):
        self.path = path
        self.message = message
        super().__init__(f"{message}: {path}")


class UnsupportedFormatError(DamaError):
    """不支持的图片格式异常"""
    def __init__(self, path: str, fmt: str = None, message: str = "不支持的图片格式"):
        self.path = path
        self.fmt = fmt
        self.message = message
        detail = f"{message}: {path}"
        if fmt:
            detail += f" (格式: {fmt})"
        super().__init__(detail)


class DetectionError(DamaError):
    """检测异常"""
    def __init__(self, message: str = "检测过程发生错误"):
        self.message = message
        super().__init__(message)


class ProcessingError(DamaError):
    """处理异常"""
    def __init__(self, path: str, message: str = "图片处理失败"):
        self.path = path
        self.message = message
        super().__init__(f"{message}: {path}")
