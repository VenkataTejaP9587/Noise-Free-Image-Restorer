from flask import Flask, render_template, request, jsonify, send_file
import cv2
import numpy as np
from PIL import Image
import io
import base64
import os
import time
from werkzeug.utils import secure_filename
import json
from pathlib import Path
import random

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class ImageProcessor:
    def __init__(self):
        self.temp_dir = 'temp'
        if not os.path.exists(self.temp_dir):
            os.makedirs(self.temp_dir)
    
    def process_image(self, image_data, settings):
        """Process image with advanced denoising and enhancement"""
        try:
            # Convert base64 to image
            image_bytes = base64.b64decode(image_data.split(',')[1])
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to OpenCV format
            opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Apply denoising based on settings
            denoised = self.apply_denoising(opencv_image, settings)
            
            # Apply enhancements
            enhanced = self.apply_enhancements(denoised, settings)
            
            # Convert back to PIL Image
            result_image = Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
            
            return result_image
            
        except Exception as e:
            print(f"Error processing image: {str(e)}")
            return None
    
    def apply_denoising(self, image, settings):
        """Apply various denoising techniques with edge preservation"""
        noise_level = settings.get('noise_level', 5)
        denoise_method = settings.get('denoise_method', 'nlm')
        
        if denoise_method == 'median':
            # Median filtering with edge preservation
            kernel_size = 3 + (noise_level - 1) * 2
            if kernel_size % 2 == 0:
                kernel_size += 1
            if kernel_size > 7:
                kernel_size = 7  # Limit to prevent excessive blurring
            
            # Apply median filter
            denoised = cv2.medianBlur(image, kernel_size)
            
            # Edge enhancement to preserve details
            denoised = self.enhance_edges(denoised, image)
            return denoised
        
        elif denoise_method == 'bilateral':
            # Bilateral filtering with optimized parameters
            d = 5 + noise_level * 2
            if d > 15:
                d = 15  # Limit to prevent excessive blurring
            
            sigma_color = 30 + noise_level * 5  # Reduced for better detail preservation
            sigma_space = 30 + noise_level * 5  # Reduced for better detail preservation
            
            # Apply bilateral filter
            denoised = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
            
            # Edge enhancement
            denoised = self.enhance_edges(denoised, image)
            return denoised
        
        elif denoise_method == 'gaussian':
            # Gaussian blur with edge preservation
            kernel_size = 3 + (noise_level - 1) * 2
            if kernel_size % 2 == 0:
                kernel_size += 1
            if kernel_size > 7:
                kernel_size = 7  # Limit to prevent excessive blurring
            
            # Apply Gaussian blur
            denoised = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
            
            # Edge enhancement
            denoised = self.enhance_edges(denoised, image)
            return denoised
        
        elif denoise_method == 'advanced':
            # Advanced denoising with multiple techniques
            return self.advanced_denoising(image, noise_level)
        
        else:  # NLM (Non-Local Means) - Enhanced version
            # Convert to LAB color space for better denoising
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Optimized NLM parameters for better detail preservation
            h = 8 + noise_level * 1.5  # Reduced h value for less aggressive denoising
            if h > 15:
                h = 15
                
            template_window_size = 7
            search_window_size = 21
            
            # Denoise each channel
            l_denoised = cv2.fastNlMeansDenoising(l, None, h, template_window_size, search_window_size)
            a_denoised = cv2.fastNlMeansDenoising(a, None, h, template_window_size, search_window_size)
            b_denoised = cv2.fastNlMeansDenoising(b, None, h, template_window_size, search_window_size)
            
            # Merge channels and convert back to BGR
            lab_denoised = cv2.merge([l_denoised, a_denoised, b_denoised])
            denoised = cv2.cvtColor(lab_denoised, cv2.COLOR_LAB2BGR)
            
            # Edge enhancement for NLM
            denoised = self.enhance_edges(denoised, image)
            return denoised
    
    def advanced_denoising(self, image, noise_level):
        """Advanced denoising combining multiple techniques"""
        # Step 1: Apply bilateral filter for initial noise reduction
        d = 5 + noise_level * 2
        if d > 15:
            d = 15
        sigma_color = 25 + noise_level * 3
        sigma_space = 25 + noise_level * 3
        
        bilateral = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        
        # Step 2: Apply NLM to bilateral result for better detail preservation
        lab = cv2.cvtColor(bilateral, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        h = 6 + noise_level * 1.2  # Even more conservative
        if h > 12:
            h = 12
            
        l_denoised = cv2.fastNlMeansDenoising(l, None, h, 7, 21)
        a_denoised = cv2.fastNlMeansDenoising(a, None, h, 7, 21)
        b_denoised = cv2.fastNlMeansDenoising(b, None, h, 7, 21)
        
        lab_denoised = cv2.merge([l_denoised, a_denoised, b_denoised])
        nlm_result = cv2.cvtColor(lab_denoised, cv2.COLOR_LAB2BGR)
        
        # Step 3: Blend original, bilateral, and NLM results
        # More weight to original in edge regions
        result = self.smart_blend(image, bilateral, nlm_result)
        
        # Step 4: Final edge enhancement
        result = self.enhance_edges(result, image)
        
        return result
    
    def smart_blend(self, original, bilateral, nlm):
        """Smart blending based on local image characteristics"""
        # Convert to grayscale for analysis
        gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        
        # Detect edges and textures
        edges = cv2.Canny(gray_orig, 30, 100)
        
        # Create weight maps
        edge_weight = edges.astype(np.float32) / 255.0
        smooth_weight = 1.0 - edge_weight
        
        # Blend images
        result = np.zeros_like(original, dtype=np.float32)
        
        for c in range(3):
            result[:,:,c] = (edge_weight * original[:,:,c] + 
                           smooth_weight * 0.6 * bilateral[:,:,c] + 
                           smooth_weight * 0.4 * nlm[:,:,c])
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def enhance_edges(self, denoised, original):
        """Enhance edges to preserve critical details"""
        # Convert to grayscale for edge detection
        gray_original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        gray_denoised = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        
        # Detect edges using Canny
        edges = cv2.Canny(gray_original, 50, 150)
        
        # Dilate edges to make them thicker
        kernel = np.ones((3,3), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)
        
        # Create mask for edge regions
        edge_mask = edges_dilated > 0
        
        # Blend original and denoised images based on edge mask
        result = denoised.copy()
        
        # For edge regions, blend more of the original image
        for c in range(3):  # For each color channel
            result[:,:,c] = np.where(edge_mask, 
                                  0.7 * denoised[:,:,c] + 0.3 * original[:,:,c],
                                  denoised[:,:,c])
        
        return result.astype(np.uint8)
    
    def apply_enhancements(self, image, settings):
        """Apply image enhancements with detail preservation"""
        enhanced = image.copy()
        
        # Advanced sharpening with edge preservation
        sharpness = settings.get('sharpness', 5)
        if sharpness > 5:
            enhanced = self.adaptive_sharpening(enhanced, sharpness)
        
        # Contrast and brightness with histogram equalization
        contrast = settings.get('contrast', 5)
        brightness = settings.get('brightness', 5)
        
        if contrast != 5 or brightness != 5:
            enhanced = self.adaptive_contrast_brightness(enhanced, contrast, brightness)
        
        # Saturation enhancement with color space optimization
        saturation = settings.get('saturation', 5)
        if saturation != 5:
            enhanced = self.adaptive_saturation(enhanced, saturation)
        
        # Color correction
        if settings.get('color_correction', False):
            enhanced = self.apply_color_correction(enhanced)
        
        # Final detail enhancement
        enhanced = self.final_detail_enhancement(enhanced)
        
        return enhanced
    
    def adaptive_sharpening(self, image, sharpness):
        """Apply adaptive sharpening that preserves edges"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply unsharp masking to L channel only
        gaussian = cv2.GaussianBlur(l, (0, 0), 1.0)
        unsharp_mask = cv2.addWeighted(l, 1.0 + (sharpness - 5) * 0.1, gaussian, -(sharpness - 5) * 0.1, 0)
        
        # Merge channels
        lab_sharpened = cv2.merge([unsharp_mask, a, b])
        return cv2.cvtColor(lab_sharpened, cv2.COLOR_LAB2BGR)
    
    def adaptive_contrast_brightness(self, image, contrast, brightness):
        """Apply adaptive contrast and brightness enhancement"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Apply contrast and brightness adjustments
        alpha = 1.0 + (contrast - 5) * 0.15  # Reduced for subtlety
        beta = (brightness - 5) * 8  # Reduced for subtlety
        
        l = cv2.convertScaleAbs(l, alpha=alpha, beta=beta)
        
        # Merge channels
        lab_enhanced = cv2.merge([l, a, b])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    def adaptive_saturation(self, image, saturation):
        """Apply adaptive saturation enhancement"""
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Apply saturation with adaptive scaling
        saturation_factor = 1.0 + (saturation - 5) * 0.08  # Reduced for subtlety
        s = cv2.multiply(s, saturation_factor)
        s = np.clip(s, 0, 255).astype(np.uint8)
        
        # Merge channels
        hsv_enhanced = cv2.merge([h, s, v])
        return cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)
    
    def final_detail_enhancement(self, image):
        """Apply final detail enhancement"""
        # Convert to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply gentle unsharp masking
        gaussian = cv2.GaussianBlur(l, (0, 0), 0.5)
        l_enhanced = cv2.addWeighted(l, 1.1, gaussian, -0.1, 0)
        l_enhanced = np.clip(l_enhanced, 0, 255).astype(np.uint8)
        
        # Merge channels
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    def apply_color_correction(self, image):
        """Apply automatic color correction"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels and convert back to BGR
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def get_image_stats(self, original, processed):
        """Calculate image processing statistics"""
        # Calculate PSNR (Peak Signal-to-Noise Ratio)
        mse = np.mean((original - processed) ** 2)
        if mse == 0:
            psnr = float('inf')
        else:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        
        # Calculate noise reduction (simplified)
        noise_reduction = min(95, max(0, psnr / 2))
        
        return {
            'psnr': round(psnr, 2),
            'noise_reduction': round(noise_reduction, 1),
            'processing_time': 0  # Will be set by the calling function
        }

# Initialize image processor
processor = ImageProcessor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    try:
        data = request.get_json()
        image_data = data.get('image')
        settings = data.get('settings', {})
        
        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400
        
        start_time = time.time()
        
        # Process the image
        result_image = processor.process_image(image_data, settings)
        
        if result_image is None:
            return jsonify({'error': 'Failed to process image'}), 500
        
        processing_time = time.time() - start_time
        
        # Convert result to base64
        buffer = io.BytesIO()
        result_image.save(buffer, format='PNG', quality=95)
        buffer.seek(0)
        result_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Calculate statistics
        original_array = np.array(Image.open(io.BytesIO(base64.b64decode(image_data.split(',')[1]))))
        processed_array = np.array(result_image)
        stats = processor.get_image_stats(original_array, processed_array)
        stats['processing_time'] = round(processing_time, 2)
        
        return jsonify({
            'success': True,
            'processed_image': f'data:image/png;base64,{result_base64}',
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/process_folder', methods=['POST'])
def process_folder():
    """Process all images in a folder"""
    try:
        data = request.get_json()
        folder_path = data.get('folder_path')
        settings = data.get('settings', {})
        
        if not folder_path:
            return jsonify({'error': 'No folder path provided'}), 400
        
        # Normalize the path for Windows compatibility
        folder_path = folder_path.strip().replace('\\', '/')
        if folder_path.endswith('/'):
            folder_path = folder_path[:-1]
        
        folder_path = Path(folder_path)
        if not folder_path.exists():
            return jsonify({'error': f'Folder does not exist: {folder_path}'}), 404
        
        if not folder_path.is_dir():
            return jsonify({'error': f'Path is not a directory: {folder_path}'}), 400
        
        # Find all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(folder_path.glob(f"*{ext}"))
            image_files.extend(folder_path.glob(f"*{ext.upper()}"))
        
        if not image_files:
            return jsonify({'error': 'No image files found in folder'}), 404
        
        # Create output folder
        output_folder = folder_path / "restored_images"
        output_folder.mkdir(exist_ok=True)
        
        results = []
        total_start_time = time.time()
        
        for i, image_file in enumerate(image_files):
            try:
                # Load image
                image = cv2.imread(str(image_file))
                if image is None:
                    continue
                
                # Convert to RGB
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
                
                # Convert to base64 for processing
                buffer = io.BytesIO()
                pil_image.save(buffer, format='JPEG', quality=95)
                buffer.seek(0)
                image_base64 = f'data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}'
                
                # Process image
                start_time = time.time()
                result_image = processor.process_image(image_base64, settings)
                processing_time = time.time() - start_time
                
                if result_image:
                    # Save processed image
                    output_filename = f"restored_{image_file.stem}.png"
                    output_path = output_folder / output_filename
                    result_image.save(output_path, format='PNG', quality=95)
                    
                    results.append({
                        'original_file': image_file.name,
                        'processed_file': output_filename,
                        'processing_time': round(processing_time, 2),
                        'status': 'success'
                    })
                else:
                    results.append({
                        'original_file': image_file.name,
                        'status': 'failed',
                        'error': 'Processing failed'
                    })
                    
            except Exception as e:
                results.append({
                    'original_file': image_file.name,
                    'status': 'failed',
                    'error': str(e)
                })
        
        total_time = time.time() - total_start_time
        successful = len([r for r in results if r['status'] == 'success'])
        
        return jsonify({
            'success': True,
            'total_images': len(image_files),
            'processed_successfully': successful,
            'failed': len(image_files) - successful,
            'total_processing_time': round(total_time, 2),
            'output_folder': str(output_folder),
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get_folder_images', methods=['POST'])
def get_folder_images():
    """Get list of images in a folder"""
    try:
        data = request.get_json()
        folder_path = data.get('folder_path')
        
        if not folder_path:
            return jsonify({'error': 'No folder path provided'}), 400
        
        # Normalize the path for Windows compatibility
        folder_path = folder_path.strip().replace('\\', '/')
        if folder_path.endswith('/'):
            folder_path = folder_path[:-1]
        
        # Convert to Path object
        folder_path = Path(folder_path)
        
        # Check if path exists
        if not folder_path.exists():
            return jsonify({'error': f'Folder does not exist: {folder_path}'}), 404
        
        # Check if it's actually a directory
        if not folder_path.is_dir():
            return jsonify({'error': f'Path is not a directory: {folder_path}'}), 400
        
        # Check if we have read permissions
        try:
            list(folder_path.iterdir())
        except PermissionError:
            return jsonify({'error': f'Permission denied: Cannot access folder {folder_path}'}), 403
        except Exception as e:
            return jsonify({'error': f'Cannot access folder: {str(e)}'}), 500
        
        # Find all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(folder_path.glob(f"*{ext}"))
            image_files.extend(folder_path.glob(f"*{ext.upper()}"))
        
        if not image_files:
            return jsonify({'error': f'No image files found in folder. Supported formats: {", ".join(image_extensions)}'}), 404
        
        # Get file info
        images_info = []
        for img_file in image_files:
            try:
                # Get file size
                file_size = img_file.stat().st_size
                
                # Get image dimensions
                image = cv2.imread(str(img_file))
                if image is not None:
                    height, width = image.shape[:2]
                    images_info.append({
                        'filename': img_file.name,
                        'size': file_size,
                        'dimensions': f"{width}x{height}",
                        'path': str(img_file)
                    })
            except Exception as e:
                print(f"Error processing file {img_file}: {str(e)}")
                continue
        
        if not images_info:
            return jsonify({'error': 'No valid image files found in folder'}), 404
        
        return jsonify({
            'success': True,
            'folder_path': str(folder_path),
            'total_images': len(images_info),
            'images': images_info
        })
        
    except Exception as e:
        print(f"Error in get_folder_images: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/get_folder_image', methods=['POST'])
def get_folder_image():
    """Get a specific image from folder by index"""
    try:
        data = request.get_json()
        folder_path = data.get('folder_path')
        image_index = data.get('image_index', 0)
        
        if not folder_path:
            return jsonify({'error': 'No folder path provided'}), 400
        
        # Normalize the path for Windows compatibility
        folder_path = folder_path.strip().replace('\\', '/')
        if folder_path.endswith('/'):
            folder_path = folder_path[:-1]
        
        folder_path = Path(folder_path)
        if not folder_path.exists():
            return jsonify({'error': f'Folder does not exist: {folder_path}'}), 404
        
        if not folder_path.is_dir():
            return jsonify({'error': f'Path is not a directory: {folder_path}'}), 400
        
        # Find all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(folder_path.glob(f"*{ext}"))
            image_files.extend(folder_path.glob(f"*{ext.upper()}"))
        
        if not image_files:
            return jsonify({'error': 'No images found in folder'}), 404
        
        # Sort files for consistent ordering
        image_files.sort()
        
        if image_index >= len(image_files):
            return jsonify({'error': f'Image index {image_index} out of range (0-{len(image_files)-1})'}), 404
        
        # Get the specific image
        image_file = image_files[image_index]
        
        # Load and convert to base64
        image = cv2.imread(str(image_file))
        if image is None:
            return jsonify({'error': f'Could not load image: {image_file.name}'}), 500
        
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # Convert to base64
        buffer = io.BytesIO()
        pil_image.save(buffer, format='JPEG', quality=95)
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Get file info
        file_size = image_file.stat().st_size
        height, width = image.shape[:2]
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{image_base64}',
            'filename': image_file.name,
            'file_size': file_size,
            'dimensions': f"{width}x{height}",
            'current_index': image_index,
            'total_images': len(image_files),
            'has_next': image_index < len(image_files) - 1,
            'has_previous': image_index > 0
        })
        
    except Exception as e:
        print(f"Error in get_folder_image: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_file(filename):
    try:
        return send_file(os.path.join(processor.temp_dir, filename), as_attachment=True)
    except Exception as e:
        return jsonify({'error': str(e)}), 404


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)