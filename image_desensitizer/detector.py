import cv2
import numpy as np
from pyzbar import pyzbar
from typing import List, Tuple, Dict, Any


class FaceDetector:
    """人脸检测器"""
    
    def __init__(self, cascade_path: str = None):
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
    
    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        检测人脸
        返回: [(x, y, width, height), ...]
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return [tuple(face) for face in faces]


class QRCodeDetector:
    """二维码/条形码检测器"""
    
    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        检测二维码和条形码
        返回: [{'type': 'QRCODE'/'BARCODE', 'rect': (x,y,w,h), 'data': str}, ...]
        """
        results = []
        barcodes = pyzbar.decode(image)
        
        for barcode in barcodes:
            (x, y, w, h) = barcode.rect
            barcode_type = barcode.type
            barcode_data = barcode.data.decode('utf-8')
            
            results.append({
                'type': barcode_type,
                'rect': (x, y, w, h),
                'data': barcode_data
            })
        
        return results


class CompositeDetector:
    """复合检测器，同时检测人脸、二维码、条形码"""
    
    def __init__(self):
        self.face_detector = FaceDetector()
        self.qr_detector = QRCodeDetector()
    
    def detect_all(self, image: np.ndarray) -> Dict[str, List[Any]]:
        """
        检测所有目标
        返回: {'faces': [...], 'qrcodes': [...], 'barcodes': [...]}
        """
        faces = self.face_detector.detect(image)
        codes = self.qr_detector.detect(image)
        
        qrcodes = [code['rect'] for code in codes if code['type'] == 'QRCODE']
        barcodes = [code['rect'] for code in codes if code['type'] != 'QRCODE']
        
        return {
            'faces': faces,
            'qrcodes': qrcodes,
            'barcodes': barcodes
        }
