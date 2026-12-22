import numpy as np
import cv2
import os
from pathlib import Path
from typing import Union, List, Dict, Optional
import yaml
from scipy import ndimage
from scipy.signal import convolve2d
import torch
from torch.utils.data import Dataset
import time
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SARDenoiser:
    """
    SAR图像去噪模块
    支持多种去噪算法，可集成到YOLO训练流程
    """
    
    def __init__(self, algorithm: str = "lee", device: str = "auto", config_path: Optional[str] = None):
        """
        初始化SAR去噪器
        
        Args:
            algorithm: 去噪算法 ('lee', 'kuan', 'bm3d', 'nlm', 'adaptive')
            device: 计算设备 ('cpu', 'cuda', 'auto')
            config_path: 参数配置文件路径
        """
        self.algorithm = algorithm.lower()
        self.device = self._setup_device(device)
        self.config = self._load_config(config_path)
        
        # 支持的算法
        self.supported_algorithms = ['lee', 'kuan', 'bm3d', 'nlm', 'adaptive']
        
        if self.algorithm not in self.supported_algorithms:
            raise ValueError(f"不支持的算法: {algorithm}. 支持的算法: {self.supported_algorithms}")
        
        logger.info(f"初始化SAR去噪器 - 算法: {algorithm}, 设备: {self.device}")
    
    def _setup_device(self, device: str) -> str:
        """设置计算设备"""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """加载参数配置"""
        default_config = {
            'lee': {
                'window_size': 7,
                'noise_variance': 0.1
            },
            'kuan': {
                'window_size': 7,
                'noise_variance': 0.1
            },
            'bm3d': {
                'sigma': 25,
                'stage_arg': {
                    'hard_threshold': 2.7
                }
            },
            'nlm': {
                'h': 10,
                'template_window_size': 7,
                'search_window_size': 21
            },
            'adaptive': {
                'window_size': 7,
                'noise_variance': 0.1,
                'edge_preservation': True
            }
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    user_config = yaml.safe_load(f)
                # 合并配置
                for algo in default_config:
                    if algo in user_config:
                        default_config[algo].update(user_config[algo])
                logger.info(f"从 {config_path} 加载配置")
            except Exception as e:
                logger.warning(f"加载配置文件失败: {e}, 使用默认配置")
        
        return default_config
    
    def denoise(self, image: Union[str, np.ndarray], **kwargs) -> np.ndarray:
        """
        对单张图像进行去噪
        
        Args:
            image: 图像路径或numpy数组
            **kwargs: 算法特定参数
            
        Returns:
            去噪后的图像
        """
        # 加载图像
        if isinstance(image, str):
            img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"无法加载图像: {image}")
        else:
            img = image.copy()
        
        # 确保图像是浮点类型
        if img.dtype != np.float32:
            img = img.astype(np.float32) / 255.0
        
        # 调用相应的去噪算法
        if self.algorithm == "lee":
            result = self._lee_filter(img, **kwargs)
        elif self.algorithm == "kuan":
            result = self._kuan_filter(img, **kwargs)
        elif self.algorithm == "bm3d":
            result = self._bm3d_filter(img, **kwargs)
        elif self.algorithm == "nlm":
            result = self._nlm_filter(img, **kwargs)
        elif self.algorithm == "adaptive":
            result = self._adaptive_filter(img, **kwargs)
        else:
            raise ValueError(f"未知算法: {self.algorithm}")
        
        # 确保输出与输入数据类型一致
        if isinstance(image, str):
            # 如果是文件路径，返回uint8类型
            result = (result * 255).astype(np.uint8)
        else:
            # 如果是numpy数组，保持原始数据类型
            if image.dtype == np.uint8:
                result = (result * 255).astype(np.uint8)
        
        return result
    
    def _lee_filter(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """Lee滤波算法"""
        window_size = kwargs.get('window_size', self.config['lee']['window_size'])
        noise_variance = kwargs.get('noise_variance', self.config['lee']['noise_variance'])
        
        # 确保窗口大小为奇数
        if window_size % 2 == 0:
            window_size += 1
        
        pad_size = window_size // 2
        padded = np.pad(image, pad_size, mode='reflect')
        result = np.zeros_like(image)
        
        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                window = padded[i:i+window_size, j:j+window_size]
                mean_val = np.mean(window)
                var_val = np.var(window)
                
                # Lee滤波公式
                if var_val > noise_variance:
                    k = 1 - noise_variance / var_val
                else:
                    k = 0
                
                result[i, j] = mean_val + k * (image[i, j] - mean_val)
        
        return np.clip(result, 0, 1)
    
    def _kuan_filter(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """Kuan滤波算法"""
        window_size = kwargs.get('window_size', self.config['kuan']['window_size'])
        noise_variance = kwargs.get('noise_variance', self.config['kuan']['noise_variance'])
        
        if window_size % 2 == 0:
            window_size += 1
        
        pad_size = window_size // 2
        padded = np.pad(image, pad_size, mode='reflect')
        result = np.zeros_like(image)
        
        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                window = padded[i:i+window_size, j:j+window_size]
                mean_val = np.mean(window)
                var_val = np.var(window)
                
                # Kuan滤波公式
                if var_val > noise_variance:
                    snr = mean_val / np.sqrt(var_val)
                    k = (1 - noise_variance / var_val) / (1 + noise_variance)
                else:
                    k = 0
                
                result[i, j] = mean_val + k * (image[i, j] - mean_val)
        
        return np.clip(result, 0, 1)
    
    def _bm3d_filter(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """BM3D去噪算法（简化实现）"""
        # 由于BM3D实现复杂，这里使用OpenCV的快速NLM作为替代
        # 实际应用中建议使用专门的BM3D库
        sigma = kwargs.get('sigma', self.config['bm3d']['sigma'])
        
        # 转换为uint8用于OpenCV处理
        img_uint8 = (image * 255).astype(np.uint8)
        
        # 使用快速NLM作为BM3D的近似
        result = cv2.fastNlMeansDenoising(img_uint8, h=sigma)
        
        return result.astype(np.float32) / 255.0
    
    def _nlm_filter(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """非局部均值去噪"""
        h = kwargs.get('h', self.config['nlm']['h'])
        template_window_size = kwargs.get('template_window_size', self.config['nlm']['template_window_size'])
        search_window_size = kwargs.get('search_window_size', self.config['nlm']['search_window_size'])
        
        # 转换为uint8用于OpenCV处理
        img_uint8 = (image * 255).astype(np.uint8)
        
        result = cv2.fastNlMeansDenoising(
            img_uint8, 
            h=h,
            templateWindowSize=template_window_size,
            searchWindowSize=search_window_size
        )
        
        return result.astype(np.float32) / 255.0
    
    def _adaptive_filter(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """自适应滤波（结合Lee和边缘检测）"""
        window_size = kwargs.get('window_size', self.config['adaptive']['window_size'])
        noise_variance = kwargs.get('noise_variance', self.config['adaptive']['noise_variance'])
        edge_preservation = kwargs.get('edge_preservation', self.config['adaptive']['edge_preservation'])
        
        if window_size % 2 == 0:
            window_size += 1
        
        # 计算边缘图
        if edge_preservation:
            edges = cv2.Canny((image * 255).astype(np.uint8), 50, 150) / 255.0
        else:
            edges = np.zeros_like(image)
        
        # 应用Lee滤波
        lee_result = self._lee_filter(image, window_size=window_size, noise_variance=noise_variance)
        
        # 边缘保护：在边缘区域减少滤波强度
        edge_mask = edges > 0.1
        result = image.copy()
        result[~edge_mask] = lee_result[~edge_mask]
        
        return np.clip(result, 0, 1)
    
    def batch_denoise(self, input_dir: str, output_dir: str, file_pattern: str = "*.png") -> None:
        """
        批量处理目录中的所有图像
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            file_pattern: 文件匹配模式
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        image_files = list(input_path.glob(file_pattern))
        logger.info(f"找到 {len(image_files)} 个图像文件")
        
        for i, img_file in enumerate(image_files):
            try:
                denoised = self.denoise(str(img_file))
                output_file = output_path / img_file.name
                cv2.imwrite(str(output_file), denoised)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"已处理 {i + 1}/{len(image_files)} 个文件")
                    
            except Exception as e:
                logger.error(f"处理 {img_file} 时出错: {e}")
        
        logger.info(f"批量去噪完成，输出目录: {output_dir}")
    
    def set_algorithm(self, algorithm: str) -> None:
        """设置去噪算法"""
        if algorithm.lower() not in self.supported_algorithms:
            raise ValueError(f"不支持的算法: {algorithm}")
        self.algorithm = algorithm.lower()
        logger.info(f"算法已设置为: {algorithm}")


class DenoisingDataset(Dataset):
    """
    用于YOLO训练的去噪数据集包装器
    """
    
    def __init__(self, original_dataset, denoiser: SARDenoiser, apply_denoising: bool = True):
        self.original_dataset = original_dataset
        self.denoiser = denoiser
        self.apply_denoising = apply_denoising
    
    def __len__(self):
        return len(self.original_dataset)
    
    def __getitem__(self, idx):
        item = self.original_dataset[idx]
        
        if self.apply_denoising:
            # 假设item包含图像数据
            if isinstance(item, (tuple, list)):
                # 如果是元组或列表，第一个元素是图像
                image = item[0]
                if isinstance(image, torch.Tensor):
                    # 如果是tensor，转换为numpy处理
                    image_np = image.numpy().transpose(1, 2, 0)
                    if image_np.shape[2] == 3:
                        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
                    denoised = self.denoiser.denoise(image_np)
                    # 转换回tensor
                    denoised_tensor = torch.from_numpy(denoised).unsqueeze(0)
                    return (denoised_tensor,) + item[1:]
                else:
                    # 如果是numpy数组
                    denoised = self.denoiser.denoise(image)
                    return (denoised,) + item[1:]
            else:
                # 如果是单个图像
                return self.denoiser.denoise(item)
        else:
            return item


def create_denoising_transform(denoiser: SARDenoiser):
    """
    创建用于YOLO数据增强的去噪变换
    
    Args:
        denoiser: SAR去噪器实例
        
    Returns:
        变换函数
    """
    def transform(image):
        return denoiser.denoise(image)
    
    return transform
