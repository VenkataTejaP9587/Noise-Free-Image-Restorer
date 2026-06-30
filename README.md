# Noise-Free Image Restorer

A Flask-based image restoration web app that denoises and enhances photos using OpenCV and Pillow.

## Features

- Upload an image and restore it using advanced denoising techniques.
- Apply enhancement options such as sharpening, contrast, brightness, saturation, and automatic color correction.
- Process an entire folder of images and save restored results to a `restored_images` folder.
- Browse folder images and request individual images via API.

## Requirements

- Python 3.10+ recommended
- `flask`
- `opencv-python`
- `pillow`
- `numpy`

## Installation

1. Create a virtual environment:

```bash
python -m venv venv
```

2. Activate the environment:

- Windows PowerShell:

```powershell
.\.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the app

```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

## API Endpoints

- `GET /` - Serve the main web UI (`templates/index.html`).
- `POST /process` - Process a single image.
  - Request JSON: `{ "image": "data:image/png;base64,...", "settings": { ... } }`
- `POST /process_folder` - Process all images in a folder.
  - Request JSON: `{ "folder_path": "C:/path/to/folder", "settings": { ... } }`
- `POST /get_folder_images` - List image files in a folder.
  - Request JSON: `{ "folder_path": "C:/path/to/folder" }`
- `POST /get_folder_image` - Get a specific folder image by index.
  - Request JSON: `{ "folder_path": "C:/path/to/folder", "image_index": 0 }`
- `GET /download/<filename>` - Download a processed file from the temporary folder.

## Supported Formats

- PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP

## Project Structure

- `app.py` - Flask app and image processing logic.
- `requirements.txt` - Python dependencies.
- `templates/index.html` - Front-end UI.
- `images/` - Example image data directories.
- `temp/` - Temporary file output location.

## Notes

- The app limits uploads to 16 MB.
- Folder processing creates `restored_images` inside the target folder.
- The built-in Flask server runs on port `5000` by default.
