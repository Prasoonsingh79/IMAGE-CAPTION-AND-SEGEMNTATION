import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import DetrImageProcessor, DetrForSegmentation
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
import io

class ImageAnalyzer:
    def __init__(self):
        print("Loading models... This might take a while for the first time.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # Load Captioning Model (BLIP)
        print("Loading BLIP model...")
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(self.device)

        # Load Segmentation Model (DETR Panoptic)
        print("Loading DETR model...")
        self.detr_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50-panoptic")
        self.detr_model = DetrForSegmentation.from_pretrained("facebook/detr-resnet-50-panoptic").to(self.device)
        print("Models loaded successfully.")

    def generate_caption(self, image_path):
        """Generates a caption for the given image."""
        try:
            with Image.open(image_path) as img:
                image = img.convert('RGB')
                inputs = self.blip_processor(image, return_tensors="pt").to(self.device)
            
            out = self.blip_model.generate(**inputs)
            caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
            return caption
        except Exception as e:
            return f"Error generating caption: {str(e)}"

    def segment_image(self, image_path):
        """Segments the image and returns detected objects with masks and boxes."""
        try:
            with Image.open(image_path) as img:
                image = img.convert('RGB')
                target_sizes = [image.size[::-1]] # (height, width)

            inputs = self.detr_processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.detr_model(**inputs)

            # Post-process results
            # Post-process results
            results = self.detr_processor.post_process_panoptic_segmentation(
                outputs, 
                target_sizes=target_sizes
            )[0]
            
            # Panoptic segmentation returns a 'segmentation' map and 'segments_info'
            panoptic_seg = results["segmentation"]
            segments_info = results["segments_info"]
            
            detected_objects = []
            for info in segments_info:
                label_id = info['label_id']
                label_name = self.detr_model.config.id2label[label_id]
                score = info.get('score', 1.0) # Panoptic might not always have score in the same way as detection
                
                # Create a binary mask for this object
                mask = (panoptic_seg == info['id']).cpu().numpy().astype(np.uint8)
                
                # Calculate bounding box from mask
                rows = np.any(mask, axis=1)
                cols = np.any(mask, axis=0)
                if not np.any(rows) or not np.any(cols):
                    continue
                    
                y_min, y_max = np.where(rows)[0][[0, -1]]
                x_min, x_max = np.where(cols)[0][[0, -1]]
                bbox = [x_min, y_min, x_max, y_max]

                detected_objects.append({
                    "label": label_name,
                    "score": score,
                    "bbox": bbox,
                    "mask": mask
                })
            
            return detected_objects, panoptic_seg.cpu().numpy()

        except Exception as e:
            print(f"Error during segmentation: {e}")
            # print full traceback for debugging
            import traceback
            traceback.print_exc()
            return [], None

    def visualize_results(self, image_path, caption, detected_objects, output_path="output.jpg"):
        """Visualizes the results and saves the output image."""
        try:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create a copy for drawing
            vis_image = image.copy()
            
            # Draw bounding boxes and masks
            for obj in detected_objects:
                bbox = obj['bbox']
                label = obj['label']
                mask = obj['mask']
                
                # Random color for each object
                color = np.random.randint(0, 255, (3,), dtype=np.uint8).tolist()
                
                # Draw Box
                cv2.rectangle(vis_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                
                # Draw Label
                cv2.putText(vis_image, label, (bbox[0], bbox[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Overlay Mask (optional, can make it semi-transparent)
                # Create colored mask
                colored_mask = np.zeros_like(vis_image)
                colored_mask[mask == 1] = color
                
                # Blend
                mask_indices = mask == 1
                vis_image[mask_indices] = cv2.addWeighted(vis_image[mask_indices], 0.5, colored_mask[mask_indices], 0.5, 0)

            plt.figure(figsize=(12, 8))
            plt.imshow(vis_image)
            plt.axis('off')
            plt.title(f"Caption: {caption}", fontsize=12, wrap=True)
            
            plt.savefig(output_path, bbox_inches='tight')
            print(f"Result saved to {output_path}")
            plt.close()
            
        except Exception as e:
            print(f"Error visualizing results: {e}")

    def get_visualized_image(self, image_path, detected_objects):
        """Returns the visualized image as a numpy array (RGB)."""
        try:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create a copy for drawing
            vis_image = image.copy()
            
            # Draw bounding boxes and masks
            for obj in detected_objects:
                bbox = obj['bbox']
                label = obj['label']
                mask = obj['mask']
                
                # Random color for each object
                color = np.random.randint(0, 255, (3,), dtype=np.uint8).tolist()
                
                # Draw Box
                cv2.rectangle(vis_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                
                # Draw Label
                cv2.putText(vis_image, label, (bbox[0], bbox[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Overlay Mask
                colored_mask = np.zeros_like(vis_image)
                colored_mask[mask == 1] = color
                
                # Blend
                mask_indices = mask == 1
                vis_image[mask_indices] = cv2.addWeighted(vis_image[mask_indices], 0.5, colored_mask[mask_indices], 0.5, 0)
            
            return vis_image

        except Exception as e:
            print(f"Error creating visualization: {e}")
            return None
