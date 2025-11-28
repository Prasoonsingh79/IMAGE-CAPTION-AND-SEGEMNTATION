import argparse
import os
from image_analyzer import ImageAnalyzer

def main():
    parser = argparse.ArgumentParser(description="Image Captioning and Segmentation Tool")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    parser.add_argument("--output", type=str, default="output.jpg", help="Path to save the output image")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image file '{args.image}' not found.")
        return

    print(f"Analyzing image: {args.image}")
    
    analyzer = ImageAnalyzer()
    
    # 1. Generate Caption
    print("Generating caption...")
    caption = analyzer.generate_caption(args.image)
    print(f"\n--- Caption ---\n{caption}\n")
    
    # 2. Segment Image
    print("Segmenting image...")
    detected_objects, _ = analyzer.segment_image(args.image)
    
    print("\n--- Detected Objects ---")
    unique_labels = set()
    for obj in detected_objects:
        unique_labels.add(obj['label'])
        print(f"- {obj['label']} (Score: {obj['score']:.2f})")
    
    print(f"\nTotal unique objects found: {len(unique_labels)}")
    print(f"Objects: {', '.join(unique_labels)}")
    
    # 3. Visualize
    print("Visualizing results...")
    analyzer.visualize_results(args.image, caption, detected_objects, args.output)
    
    print("\nAnalysis Complete!")

if __name__ == "__main__":
    main()
