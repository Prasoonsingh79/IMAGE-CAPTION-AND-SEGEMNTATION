# Image Captioning and Segmentation Tool

This project uses AI models to analyze images, providing a descriptive caption and identifying objects with segmentation masks.

## Features
- **Image Captioning**: Uses `Salesforce/blip-image-captioning-base` to generate accurate descriptions.
- **Image Segmentation**: Uses `facebook/detr-resnet-50-panoptic` to detect and segment objects.
- **Visualization**: Overlays bounding boxes, labels, and masks on the image.

## Installation

1.  **Prerequisites**: Python 3.8+
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This will install PyTorch and Transformers. The first run will also download the models (approx 1-2 GB).*

## Usage

### Command Line Interface (CLI)
Run the script from the command line:

```bash
python main.py --image <path_to_your_image.jpg>
```

### Web Interface (Streamlit)
Run the interactive web app:

```bash
streamlit run app.py
```

## Output
- **CLI**: Prints caption/objects and saves `output.jpg`.
- **Web App**: Displays results interactively in your browser.

